use std::ptr;

#[cfg(windows)]
mod platform {
    use super::ptr;

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(addr: *mut u8, size: usize, alloc_type: u32, protect: u32) -> *mut u8;
        fn VirtualProtect(addr: *mut u8, size: usize, new_protect: u32, old_protect: *mut u32) -> i32;
        fn VirtualFree(addr: *mut u8, size: usize, free_type: u32) -> i32;
    }

    pub unsafe fn alloc_exec(code: &[u8]) -> Result<(*mut u8, usize), String> {
        let page_size = 4096usize;
        let alloc_size = (code.len() + page_size - 1) & !(page_size - 1);
        let p = unsafe {
            VirtualAlloc(
                ptr::null_mut(),
                alloc_size,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        if p.is_null() {
            return Err("VirtualAlloc failed".into());
        }
        unsafe {
            ptr::copy_nonoverlapping(code.as_ptr(), p, code.len());
            let mut old_prot = 0u32;
            if VirtualProtect(p, alloc_size, PAGE_EXECUTE_READ, &mut old_prot) == 0 {
                VirtualFree(p, 0, MEM_RELEASE);
                return Err("VirtualProtect(PAGE_EXECUTE_READ) failed".into());
            }
        }
        Ok((p, alloc_size))
    }

    pub unsafe fn free_exec(p: *mut u8, _alloc_size: usize) {
        if !p.is_null() {
            unsafe {
                VirtualFree(p, 0, MEM_RELEASE);
            }
        }
    }
}

#[cfg(unix)]
mod platform {
    use super::ptr;

    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    const MAP_PRIVATE: i32 = 0x02;
    #[cfg(target_os = "linux")]
    const MAP_ANONYMOUS: i32 = 0x20;
    #[cfg(not(target_os = "linux"))]
    const MAP_ANONYMOUS: i32 = 0x1000;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    const MAP_JIT: i32 = 0x0800;

    unsafe extern "C" {
        fn mmap(
            addr: *mut u8,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut u8;
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut u8, len: usize) -> i32;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        fn pthread_jit_write_protect_np(enabled: i32);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        fn sys_icache_invalidate(start: *mut u8, len: usize);
    }

    pub unsafe fn alloc_exec(code: &[u8]) -> Result<(*mut u8, usize), String> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let page_size = 16384usize;
            let alloc_size = (code.len() + page_size - 1) & !(page_size - 1);
            let p = unsafe {
                mmap(
                    ptr::null_mut(),
                    alloc_size,
                    PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT,
                    -1,
                    0,
                )
            };
            if p.is_null() || (p as isize) == -1 {
                return Err("mmap(MAP_JIT) failed on Apple Silicon".into());
            }
            unsafe {
                pthread_jit_write_protect_np(0);
                ptr::copy_nonoverlapping(code.as_ptr(), p, code.len());
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(p, code.len());
            }
            return Ok((p, alloc_size));
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let page_size = 4096usize;
            let alloc_size = (code.len() + page_size - 1) & !(page_size - 1);
            let p = unsafe {
                mmap(
                    ptr::null_mut(),
                    alloc_size,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if p.is_null() || (p as isize) == -1 {
                return Err("mmap failed".into());
            }
            unsafe {
                ptr::copy_nonoverlapping(code.as_ptr(), p, code.len());
                if mprotect(p, alloc_size, PROT_READ | PROT_EXEC) != 0 {
                    munmap(p, alloc_size);
                    return Err("mprotect(PROT_READ | PROT_EXEC) failed".into());
                }
                #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
                {
                    let mut addr = (p as usize) & !63usize;
                    let end = (p as usize) + code.len();
                    while addr < end {
                        core::arch::asm!("dc cvau, {0}", in(reg) addr, options(nostack, preserves_flags));
                        addr += 64;
                    }
                    core::arch::asm!("dsb ish", options(nostack, preserves_flags));
                    let mut addr = (p as usize) & !63usize;
                    while addr < end {
                        core::arch::asm!("ic ivau, {0}", in(reg) addr, options(nostack, preserves_flags));
                        addr += 64;
                    }
                    core::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
                }
            }
            Ok((p, alloc_size))
        }
    }

    pub unsafe fn free_exec(p: *mut u8, alloc_size: usize) {
        if !p.is_null() {
            unsafe {
                munmap(p, alloc_size);
            }
        }
    }
}

/// W^X Executable Memory Buffer holding native x86-64 machine code compiled by NOEMA.
/// Supports both Windows (`VirtualAlloc`/`VirtualProtect`) and Linux/Unix (`mmap`/`mprotect`).
pub struct JitCode {
    ptr: *mut u8,
    alloc_size: usize,
    pub bytes: Vec<u8>,
    pub disasm_notes: Vec<String>,
}

// Safety: Executable code buffer is immutable once W^X protection flips to RX.
unsafe impl Send for JitCode {}
unsafe impl Sync for JitCode {}

impl JitCode {
    pub fn from_bytes(code: Vec<u8>, disasm_notes: Vec<String>) -> Result<Self, String> {
        if code.is_empty() {
            return Err("cannot create empty JIT buffer".into());
        }
        let (ptr, alloc_size) = unsafe { platform::alloc_exec(&code)? };
        Ok(Self {
            ptr,
            alloc_size,
            bytes: code,
            disasm_notes,
        })
    }

    #[inline]
    pub fn code_len(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    pub fn as_fn1(&self) -> extern "C" fn(i64) -> i64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    #[inline]
    pub fn as_fn2(&self) -> extern "C" fn(i64, i64) -> i64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    #[inline]
    pub fn as_fn3(&self) -> extern "C" fn(i64, i64, i64) -> i64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    #[inline]
    pub fn as_fn4(&self) -> extern "C" fn(i64, i64, i64, i64) -> i64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    #[inline]
    pub fn as_tuple_fn(&self) -> extern "C" fn(*mut i64) {
        unsafe { std::mem::transmute(self.ptr) }
    }

    #[inline]
    pub fn as_array_fn(&self) -> extern "C" fn(*const i64, usize, i64, i64) -> i64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    #[inline]
    pub fn as_byte_scan_fn(&self) -> extern "C" fn(*const u8, usize, u64) -> i64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    #[inline]
    pub fn as_dot_i8_fn(&self) -> extern "C" fn(*const i8, *const i8, usize) -> i64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    #[inline]
    pub fn as_map_f32_fn(&self) -> extern "C" fn(*const f32, *mut f32, usize, f32) {
        unsafe { std::mem::transmute(self.ptr) }
    }

    #[inline]
    pub fn as_array_filter_fn(&self) -> extern "C" fn(*const i64, *mut i64, usize, i64) -> usize {
        unsafe { std::mem::transmute(self.ptr) }
    }

    pub fn hex_dump(&self) -> String {
        self.bytes
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

impl Drop for JitCode {
    fn drop(&mut self) {
        unsafe {
            platform::free_exec(self.ptr, self.alloc_size);
        }
    }
}
