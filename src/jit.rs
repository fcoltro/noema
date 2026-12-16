use std::ptr;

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

/// W^X Executable Memory Buffer holding native x86-64 machine code compiled by NOEMA.
pub struct JitCode {
    ptr: *mut u8,
    alloc_size: usize,
    pub bytes: Vec<u8>,
    pub disasm_notes: Vec<String>,
}

// Safety: Executable code buffer is immutable once VirtualProtect sets PAGE_EXECUTE_READ.
unsafe impl Send for JitCode {}
unsafe impl Sync for JitCode {}

impl JitCode {
    pub fn from_bytes(code: Vec<u8>, disasm_notes: Vec<String>) -> Result<Self, String> {
        if code.is_empty() {
            return Err("cannot create empty JIT buffer".into());
        }
        let page_size = 4096usize;
        let alloc_size = (code.len() + page_size - 1) & !(page_size - 1);
        let ptr = unsafe { VirtualAlloc(ptr::null_mut(), alloc_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        if ptr.is_null() {
            return Err("VirtualAlloc failed".into());
        }
        unsafe {
            ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
            let mut old_prot = 0u32;
            let ok = VirtualProtect(ptr, alloc_size, PAGE_EXECUTE_READ, &mut old_prot);
            if ok == 0 {
                VirtualFree(ptr, 0, MEM_RELEASE);
                return Err("VirtualProtect(PAGE_EXECUTE_READ) failed".into());
            }
        }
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

    /// Cast to a 1-arg native scalar function `fn(i64) -> i64`.
    #[inline]
    pub fn as_fn1(&self) -> extern "C" fn(i64) -> i64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    /// Cast to a 2-arg native scalar function `fn(i64, i64) -> i64`.
    #[inline]
    pub fn as_fn2(&self) -> extern "C" fn(i64, i64) -> i64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    /// Cast to a 3-arg native scalar function `fn(i64, i64, i64) -> i64`.
    #[inline]
    pub fn as_fn3(&self) -> extern "C" fn(i64, i64, i64) -> i64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    /// Cast to a 4-arg native scalar function `fn(i64, i64, i64, i64) -> i64`.
    #[inline]
    pub fn as_fn4(&self) -> extern "C" fn(i64, i64, i64, i64) -> i64 {
        unsafe { std::mem::transmute(self.ptr) }
    }

    /// Cast to an in-place tuple function `fn(*mut i64)` (e.g. sort4/sort5/sort6).
    #[inline]
    pub fn as_tuple_fn(&self) -> extern "C" fn(*mut i64) {
        unsafe { std::mem::transmute(self.ptr) }
    }

    /// Cast to an RVSDG array kernel `fn(*const i64, usize, i64, i64) -> i64`.
    #[inline]
    pub fn as_array_fn(&self) -> extern "C" fn(*const i64, usize, i64, i64) -> i64 {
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
        if !self.ptr.is_null() {
            unsafe {
                let _ = self.alloc_size;
                VirtualFree(self.ptr, 0, MEM_RELEASE);
            }
        }
    }
}
