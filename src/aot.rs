use std::fs;
use std::path::Path;

use crate::ir::{Program, ProgramKind};
use crate::x86_64::compile_program;

/// Descriptor of a compiled native function exported into an AOT artifact (`.dll`, `.obj`, `.o`, `.h`, `.py`).
#[derive(Clone, Debug)]
pub struct ExportedKernel {
    pub symbol: String,
    pub kind: ProgramKind,
    pub arity: u8,
    pub code: Vec<u8>,
}

impl ExportedKernel {
    pub fn from_program(symbol: impl Into<String>, prog: &Program) -> Result<Self, String> {
        let jit = compile_program(prog, false)?;
        Ok(Self {
            symbol: symbol.into(),
            kind: prog.kind.clone(),
            arity: prog.graph.arity,
            code: jit.bytes.clone(),
        })
    }
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Emit a 100% standalone, zero-dependency Windows x64 PE32+ `.dll` exporting all kernels!
/// Loadable directly from Python (`ctypes.CDLL`), C/C++ (`LoadLibrary`/`GetProcAddress`), Rust, C#, etc.
/// Requires ZERO external linkers (`link.exe` / `lld` not needed!).
pub fn emit_windows_pe_dll(dll_name: &str, kernels: &[ExportedKernel]) -> Result<Vec<u8>, String> {
    if kernels.is_empty() {
        return Err("cannot emit DLL with zero exported kernels".into());
    }

    // Windows GetProcAddress binary-searches AddressOfNames -> MUST sort exports lexicographically!
    let mut sorted: Vec<&ExportedKernel> = kernels.iter().collect();
    sorted.sort_by(|a, b| a.symbol.as_bytes().cmp(b.symbol.as_bytes()));

    // 1. Build `.text` section:
    //    Offset 0x00: minimal DllMain (`mov eax, 1; ret` = 6 bytes, padded to 16 bytes)
    //    Followed by each exported kernel aligned to 16-byte boundaries for optimal x86-64 fetch!
    let mut text = Vec::new();
    text.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]); // mov eax, 1; ret
    text.resize(16, 0xCC);

    let mut fn_offsets: Vec<u32> = Vec::with_capacity(sorted.len());
    for k in &sorted {
        let off = text.len() as u32;
        fn_offsets.push(off);
        text.extend_from_slice(&k.code);
        let padded = align_up(text.len(), 16);
        text.resize(padded, 0xCC);
    }

    let file_align: usize = 0x200;
    let sect_align: usize = 0x1000;
    let text_rva: u32 = 0x1000;
    let text_vsize: u32 = text.len() as u32;
    let text_raw_size: u32 = align_up(text.len(), file_align) as u32;
    let edata_rva: u32 = text_rva + align_up(text.len(), sect_align) as u32;

    // 2. Build `.edata` section (IMAGE_EXPORT_DIRECTORY + EAT + Name Pointer Table + Ordinals + Strings)
    let n = sorted.len();
    let eat_off: u32 = 40;
    let name_ptrs_off: u32 = eat_off + (n as u32) * 4;
    let ordinals_off: u32 = name_ptrs_off + (n as u32) * 4;
    let mut strings_off: u32 = ordinals_off + (n as u32) * 2;
    strings_off = align_up(strings_off as usize, 4) as u32;

    let mut string_blob = Vec::new();
    let dll_name_rva = edata_rva + strings_off + string_blob.len() as u32;
    string_blob.extend_from_slice(dll_name.as_bytes());
    string_blob.push(0);

    let mut name_rvas = Vec::with_capacity(n);
    for k in &sorted {
        let rva = edata_rva + strings_off + string_blob.len() as u32;
        name_rvas.push(rva);
        string_blob.extend_from_slice(k.symbol.as_bytes());
        string_blob.push(0);
    }

    let mut edata = Vec::new();
    // IMAGE_EXPORT_DIRECTORY (40 bytes)
    push_u32(&mut edata, 0); // Characteristics
    push_u32(&mut edata, 0); // TimeDateStamp
    push_u16(&mut edata, 0); // MajorVersion
    push_u16(&mut edata, 2); // MinorVersion
    push_u32(&mut edata, dll_name_rva); // Name RVA
    push_u32(&mut edata, 1); // Ordinal Base
    push_u32(&mut edata, n as u32); // NumberOfFunctions
    push_u32(&mut edata, n as u32); // NumberOfNames
    push_u32(&mut edata, edata_rva + eat_off); // AddressOfFunctions
    push_u32(&mut edata, edata_rva + name_ptrs_off); // AddressOfNames
    push_u32(&mut edata, edata_rva + ordinals_off); // AddressOfNameOrdinals

    // Export Address Table (RVAs into .text)
    for &off in &fn_offsets {
        push_u32(&mut edata, text_rva + off);
    }
    // Name Pointer Table
    for &nrva in &name_rvas {
        push_u32(&mut edata, nrva);
    }
    // Ordinal Table
    for i in 0..n {
        push_u16(&mut edata, i as u16);
    }
    edata.resize(strings_off as usize, 0);
    edata.extend_from_slice(&string_blob);

    let edata_vsize: u32 = edata.len() as u32;
    let edata_raw_size: u32 = align_up(edata.len(), file_align) as u32;
    let size_of_image: u32 = edata_rva + align_up(edata.len(), sect_align) as u32;

    // 3. Assemble PE32+ Headers (512 bytes)
    let mut pe = Vec::with_capacity(file_align + text_raw_size as usize + edata_raw_size as usize);

    // DOS Header (64 bytes)
    pe.extend_from_slice(b"MZ");
    pe.resize(0x3C, 0);
    push_u32(&mut pe, 0x40); // e_lfanew -> PE signature at 0x40

    // PE Signature + COFF File Header (24 bytes)
    pe.extend_from_slice(b"PE\0\0");
    push_u16(&mut pe, 0x8664); // IMAGE_FILE_MACHINE_AMD64
    push_u16(&mut pe, 2); // NumberOfSections (.text, .edata)
    push_u32(&mut pe, 0); // TimeDateStamp
    push_u32(&mut pe, 0); // PointerToSymbolTable
    push_u32(&mut pe, 0); // NumberOfSymbols
    push_u16(&mut pe, 240); // SizeOfOptionalHeader (PE32+)
    push_u16(&mut pe, 0x2022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE | DLL

    // Optional Header PE32+ (240 bytes)
    push_u16(&mut pe, 0x020B); // Magic = PE32+
    pe.push(14); // MajorLinkerVersion
    pe.push(0); // MinorLinkerVersion
    push_u32(&mut pe, text_raw_size); // SizeOfCode
    push_u32(&mut pe, edata_raw_size); // SizeOfInitializedData
    push_u32(&mut pe, 0); // SizeOfUninitializedData
    push_u32(&mut pe, text_rva); // AddressOfEntryPoint -> DllMain at .text+0
    push_u32(&mut pe, text_rva); // BaseOfCode
    push_u64(&mut pe, 0x0000_0001_8000_0000); // ImageBase
    push_u32(&mut pe, sect_align as u32); // SectionAlignment
    push_u32(&mut pe, file_align as u32); // FileAlignment
    push_u16(&mut pe, 6); // MajorOSVersion
    push_u16(&mut pe, 0); // MinorOSVersion
    push_u16(&mut pe, 0); // MajorImageVersion
    push_u16(&mut pe, 2); // MinorImageVersion
    push_u16(&mut pe, 6); // MajorSubsystemVersion
    push_u16(&mut pe, 0); // MinorSubsystemVersion
    push_u32(&mut pe, 0); // Win32VersionValue
    push_u32(&mut pe, size_of_image); // SizeOfImage
    push_u32(&mut pe, file_align as u32); // SizeOfHeaders
    push_u32(&mut pe, 0); // CheckSum
    push_u16(&mut pe, 3); // Subsystem = WINDOWS_CUI
    push_u16(&mut pe, 0x0160); // HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT
    push_u64(&mut pe, 0x0010_0000); // SizeOfStackReserve
    push_u64(&mut pe, 0x0000_1000); // SizeOfStackCommit
    push_u64(&mut pe, 0x0010_0000); // SizeOfHeapReserve
    push_u64(&mut pe, 0x0000_1000); // SizeOfHeapCommit
    push_u32(&mut pe, 0); // LoaderFlags
    push_u32(&mut pe, 16); // NumberOfRvaAndSizes

    // Data Directory [0] = Export Directory; [1..16] = zeros
    push_u32(&mut pe, edata_rva);
    push_u32(&mut pe, edata_vsize);
    for _ in 1..16 {
        push_u64(&mut pe, 0);
    }

    // Section Header 1: .text (40 bytes)
    pe.extend_from_slice(b".text\0\0\0");
    push_u32(&mut pe, text_vsize);
    push_u32(&mut pe, text_rva);
    push_u32(&mut pe, text_raw_size);
    push_u32(&mut pe, file_align as u32); // PointerToRawData
    push_u32(&mut pe, 0); // PointerToRelocations
    push_u32(&mut pe, 0); // PointerToLinenumbers
    push_u16(&mut pe, 0); // NumberOfRelocations
    push_u16(&mut pe, 0); // NumberOfLinenumbers
    push_u32(&mut pe, 0x6000_0020); // CNT_CODE | MEM_EXECUTE | MEM_READ

    // Section Header 2: .edata (40 bytes)
    pe.extend_from_slice(b".edata\0\0");
    push_u32(&mut pe, edata_vsize);
    push_u32(&mut pe, edata_rva);
    push_u32(&mut pe, edata_raw_size);
    push_u32(&mut pe, file_align as u32 + text_raw_size); // PointerToRawData
    push_u32(&mut pe, 0);
    push_u32(&mut pe, 0);
    push_u16(&mut pe, 0);
    push_u16(&mut pe, 0);
    push_u32(&mut pe, 0x4000_0040); // CNT_INITIALIZED_DATA | MEM_READ

    debug_assert!(pe.len() <= file_align);
    pe.resize(file_align, 0);

    // Write padded .text section
    pe.extend_from_slice(&text);
    pe.resize(file_align + text_raw_size as usize, 0);

    // Write padded .edata section
    pe.extend_from_slice(&edata);
    pe.resize(file_align + text_raw_size as usize + edata_raw_size as usize, 0);

    Ok(pe)
}

/// Emit a standard Windows x64 COFF `.obj` relocatable object file (linkable with MSVC/Rust/LLD).
pub fn emit_windows_coff_obj(kernels: &[ExportedKernel]) -> Result<Vec<u8>, String> {
    if kernels.is_empty() {
        return Err("cannot emit COFF .obj with zero kernels".into());
    }
    let mut text = Vec::new();
    let mut offsets = Vec::with_capacity(kernels.len());
    for k in kernels {
        offsets.push(text.len() as u32);
        text.extend_from_slice(&k.code);
        let padded = align_up(text.len(), 16);
        text.resize(padded, 0xCC);
    }

    let text_file_off = 20 + 40; // COFF header (20B) + 1 section header (40B)
    let symtab_off = text_file_off + text.len();

    let mut strtab = vec![0u8; 4]; // first 4 bytes = total size of string table
    let mut syms = Vec::new();
    for (i, k) in kernels.iter().enumerate() {
        let name_bytes = k.symbol.as_bytes();
        if name_bytes.len() <= 8 {
            let mut short = [0u8; 8];
            short[..name_bytes.len()].copy_from_slice(name_bytes);
            syms.extend_from_slice(&short);
        } else {
            let str_off = strtab.len() as u32;
            strtab.extend_from_slice(name_bytes);
            strtab.push(0);
            push_u32(&mut syms, 0);
            push_u32(&mut syms, str_off);
        }
        push_u32(&mut syms, offsets[i]); // Value (offset in .text)
        push_u16(&mut syms, 1); // SectionNumber = 1 (.text)
        push_u16(&mut syms, 0x0020); // Type = function
        syms.push(2); // StorageClass = IMAGE_SYM_CLASS_EXTERNAL
        syms.push(0); // NumberOfAuxSymbols
    }
    let strtab_len = strtab.len() as u32;
    strtab[0..4].copy_from_slice(&strtab_len.to_le_bytes());

    let mut obj = Vec::with_capacity(symtab_off + syms.len() + strtab.len());
    // COFF File Header (20 bytes)
    push_u16(&mut obj, 0x8664); // AMD64
    push_u16(&mut obj, 1); // 1 section (.text)
    push_u32(&mut obj, 0); // TimeDateStamp
    push_u32(&mut obj, symtab_off as u32);
    push_u32(&mut obj, kernels.len() as u32);
    push_u16(&mut obj, 0); // SizeOfOptionalHeader
    push_u16(&mut obj, 0); // Characteristics

    // Section Header: .text (40 bytes)
    obj.extend_from_slice(b".text\0\0\0");
    push_u32(&mut obj, 0); // VirtualSize (0 in COFF .obj)
    push_u32(&mut obj, 0); // VirtualAddress
    push_u32(&mut obj, text.len() as u32);
    push_u32(&mut obj, text_file_off as u32);
    push_u32(&mut obj, 0);
    push_u32(&mut obj, 0);
    push_u16(&mut obj, 0);
    push_u16(&mut obj, 0);
    push_u32(&mut obj, 0x6050_0020); // CODE | EXECUTE | READ | ALIGN_16BYTES

    obj.extend_from_slice(&text);
    obj.extend_from_slice(&syms);
    obj.extend_from_slice(&strtab);
    Ok(obj)
}

/// Emit a standard Linux/Unix x86-64 ELF64 relocatable `.o` object file (linkable via `cc -shared` / `ld` / `rustc`).
pub fn emit_linux_elf64_obj(kernels: &[ExportedKernel]) -> Result<Vec<u8>, String> {
    if kernels.is_empty() {
        return Err("cannot emit ELF64 .o with zero kernels".into());
    }
    let mut text = Vec::new();
    let mut offsets = Vec::with_capacity(kernels.len());
    let mut sizes = Vec::with_capacity(kernels.len());
    for k in kernels {
        offsets.push(text.len() as u64);
        sizes.push(k.code.len() as u64);
        text.extend_from_slice(&k.code);
        let padded = align_up(text.len(), 16);
        text.resize(padded, 0x90);
    }

    // String table (.strtab)
    let mut strtab = vec![0u8];
    let mut sym_name_offs = Vec::with_capacity(kernels.len());
    for k in kernels {
        sym_name_offs.push(strtab.len() as u32);
        strtab.extend_from_slice(k.symbol.as_bytes());
        strtab.push(0);
    }

    // Section header string table (.shstrtab)
    let mut shstrtab = vec![0u8];
    let sh_text_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".text\0");
    let sh_symtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".symtab\0");
    let sh_strtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".strtab\0");
    let sh_shstrtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");

    // Symbol table (.symtab): entry 0 = null symbol, entries 1..=N = global STT_FUNC symbols
    let mut symtab = vec![0u8; 24]; // Elf64_Sym null entry
    for (i, _) in kernels.iter().enumerate() {
        push_u32(&mut symtab, sym_name_offs[i]); // st_name
        symtab.push((1 << 4) | 2); // st_info = STB_GLOBAL (1) << 4 | STT_FUNC (2)
        symtab.push(0); // st_other = STV_DEFAULT
        push_u16(&mut symtab, 1); // st_shndx = section 1 (.text)
        push_u64(&mut symtab, offsets[i]); // st_value
        push_u64(&mut symtab, sizes[i]); // st_size
    }

    // Layout: Elf64_Ehdr (64B) | .text | .symtab | .strtab | .shstrtab | 5 * Elf64_Shdr (64B each)
    let text_off = 64u64;
    let symtab_off = align_up((text_off as usize) + text.len(), 8) as u64;
    let strtab_off = symtab_off + symtab.len() as u64;
    let shstrtab_off = strtab_off + strtab.len() as u64;
    let shdr_off = align_up((shstrtab_off as usize) + shstrtab.len(), 8) as u64;

    let mut elf = Vec::new();
    // ELF64 Header (64 bytes)
    elf.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0]); // ELF64, LE, v1, SysV
    elf.resize(16, 0);
    push_u16(&mut elf, 1); // e_type = ET_REL
    push_u16(&mut elf, 62); // e_machine = EM_X86_64
    push_u32(&mut elf, 1); // e_version
    push_u64(&mut elf, 0); // e_entry
    push_u64(&mut elf, 0); // e_phoff
    push_u64(&mut elf, shdr_off); // e_shoff
    push_u32(&mut elf, 0); // e_flags
    push_u16(&mut elf, 64); // e_ehsize
    push_u16(&mut elf, 0); // e_phentsize
    push_u16(&mut elf, 0); // e_phnum
    push_u16(&mut elf, 64); // e_shentsize
    push_u16(&mut elf, 5); // e_shnum (NULL, .text, .symtab, .strtab, .shstrtab)
    push_u16(&mut elf, 4); // e_shstrndx = section 4 (.shstrtab)

    elf.extend_from_slice(&text);
    elf.resize(symtab_off as usize, 0);
    elf.extend_from_slice(&symtab);
    elf.extend_from_slice(&strtab);
    elf.extend_from_slice(&shstrtab);
    elf.resize(shdr_off as usize, 0);

    let push_shdr = |out: &mut Vec<u8>,
                     name: u32,
                     ty: u32,
                     flags: u64,
                     off: u64,
                     size: u64,
                     link: u32,
                     info: u32,
                     align: u64,
                     entsize: u64| {
        push_u32(out, name);
        push_u32(out, ty);
        push_u64(out, flags);
        push_u64(out, 0); // sh_addr
        push_u64(out, off);
        push_u64(out, size);
        push_u32(out, link);
        push_u32(out, info);
        push_u64(out, align);
        push_u64(out, entsize);
    };

    // 0: SHT_NULL
    push_shdr(&mut elf, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    // 1: .text (SHT_PROGBITS=1, SHF_ALLOC|SHF_EXECINSTR=6)
    push_shdr(&mut elf, sh_text_name, 1, 6, text_off, text.len() as u64, 0, 0, 16, 0);
    // 2: .symtab (SHT_SYMTAB=2, link=3 (.strtab), info=1 (first non-local symbol))
    push_shdr(&mut elf, sh_symtab_name, 2, 0, symtab_off, symtab.len() as u64, 3, 1, 8, 24);
    // 3: .strtab (SHT_STRTAB=3)
    push_shdr(&mut elf, sh_strtab_name, 3, 0, strtab_off, strtab.len() as u64, 0, 0, 1, 0);
    // 4: .shstrtab (SHT_STRTAB=3)
    push_shdr(&mut elf, sh_shstrtab_name, 3, 0, shstrtab_off, shstrtab.len() as u64, 0, 0, 1, 0);

    Ok(elf)
}

/// Generate a standard C/C++ header (`.h`) for calling NOEMA-compiled native libraries!
pub fn emit_c_header(kernels: &[ExportedKernel]) -> String {
    let mut s = String::from(
        "/* Auto-generated by NOEMA v0.2 AOT Compiler — Zero-Dependency Native C ABI */\n\
         #ifndef NOEMA_KERNELS_H\n\
         #define NOEMA_KERNELS_H\n\
         #include <stdint.h>\n\
         #include <stddef.h>\n\n\
         #ifdef __cplusplus\n\
         extern \"C\" {\n\
         #endif\n\n",
    );
    for k in kernels {
        let sig = match &k.kind {
            ProgramKind::Scalar => {
                let params: Vec<String> = (0..k.arity).map(|i| format!("int64_t a{i}")).collect();
                format!("int64_t {}({});", k.symbol, params.join(", "))
            }
            ProgramKind::InPlaceTuple { .. } => {
                format!("void {}(int64_t* ptr);", k.symbol)
            }
            ProgramKind::ArrayFold { .. } | ProgramKind::ArrayScan { .. } => {
                format!(
                    "int64_t {}(const int64_t* ptr, size_t len, int64_t p0, int64_t p1);",
                    k.symbol
                )
            }
            ProgramKind::ByteScan { .. } => {
                format!("int64_t {}(const uint8_t* ptr, size_t len, uint64_t param);", k.symbol)
            }
            ProgramKind::DotI8 { .. } => {
                format!("int64_t {}(const int8_t* a, const int8_t* b, size_t len);", k.symbol)
            }
            ProgramKind::ArrayMapF32 { .. } => {
                format!("void {}(const float* in_ptr, float* out_ptr, size_t len, float p0);", k.symbol)
            }
            ProgramKind::ArrayFilter { .. } => {
                format!("size_t {}(const int64_t* in_ptr, int64_t* out_ptr, size_t len, int64_t p0);", k.symbol)
            }
        };
        s.push_str(&sig);
        s.push('\n');
    }
    s.push_str("\n#ifdef __cplusplus\n}\n#endif\n#endif /* NOEMA_KERNELS_H */\n");
    s
}

/// Generate a zero-dependency Python `ctypes` wrapper module calling NOEMA's compiled native library!
pub fn emit_python_bindings(lib_filename: &str, kernels: &[ExportedKernel]) -> String {
    let mut s = format!(
        "\"\"\"Auto-generated Python ctypes bindings for NOEMA native library `{lib_filename}`.\"\"\"\n\
         import ctypes\n\
         import os\n\n\
         _LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), {lib_filename:?})\n\
         lib = ctypes.CDLL(_LIB_PATH)\n\n"
    );
    for k in kernels {
        match &k.kind {
            ProgramKind::Scalar => {
                let args = vec!["ctypes.c_int64"; k.arity as usize].join(", ");
                s.push_str(&format!(
                    "lib.{sym}.argtypes = [{args}]\nlib.{sym}.restype = ctypes.c_int64\n",
                    sym = k.symbol
                ));
            }
            ProgramKind::InPlaceTuple { .. } => {
                s.push_str(&format!(
                    "lib.{sym}.argtypes = [ctypes.POINTER(ctypes.c_int64)]\nlib.{sym}.restype = None\n",
                    sym = k.symbol
                ));
            }
            ProgramKind::ArrayFold { .. } | ProgramKind::ArrayScan { .. } => {
                s.push_str(&format!(
                    "lib.{sym}.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, ctypes.c_int64, ctypes.c_int64]\n\
                     lib.{sym}.restype = ctypes.c_int64\n",
                    sym = k.symbol
                ));
            }
            ProgramKind::ByteScan { .. } => {
                s.push_str(&format!(
                    "lib.{sym}.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]\n\
                     lib.{sym}.restype = ctypes.c_int64\n",
                    sym = k.symbol
                ));
            }
            ProgramKind::DotI8 { .. } => {
                s.push_str(&format!(
                    "lib.{sym}.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8), ctypes.c_size_t]\n\
                     lib.{sym}.restype = ctypes.c_int64\n",
                    sym = k.symbol
                ));
            }
            ProgramKind::ArrayMapF32 { .. } => {
                s.push_str(&format!(
                    "lib.{sym}.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_float]\n\
                     lib.{sym}.restype = None\n",
                    sym = k.symbol
                ));
            }
            ProgramKind::ArrayFilter { .. } => {
                s.push_str(&format!(
                    "lib.{sym}.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, ctypes.c_int64]\n\
                     lib.{sym}.restype = ctypes.c_size_t\n",
                    sym = k.symbol
                ));
            }
        }
    }
    s
}

/// Write a complete native AOT bundle (Windows PE32+ `.dll` + `.obj`, Linux ELF64 `.o`, C `.h`, Python `.py`)!
pub fn write_aot_bundle(out_dir: &Path, base_name: &str, kernels: &[ExportedKernel]) -> Result<AotBundlePaths, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("failed creating AOT dir: {e}"))?;
    let dll_name = format!("{base_name}.dll");
    let dll_path = out_dir.join(&dll_name);
    let obj_path = out_dir.join(format!("{base_name}.obj"));
    let elf_path = out_dir.join(format!("{base_name}.o"));
    let header_path = out_dir.join(format!("{base_name}.h"));
    let py_path = out_dir.join(format!("{base_name}.py"));

    let dll_bytes = emit_windows_pe_dll(&dll_name, kernels)?;
    let obj_bytes = emit_windows_coff_obj(kernels)?;
    let elf_bytes = emit_linux_elf64_obj(kernels)?;
    let header = emit_c_header(kernels);
    let py = emit_python_bindings(&dll_name, kernels);

    fs::write(&dll_path, &dll_bytes).map_err(|e| e.to_string())?;
    fs::write(&obj_path, &obj_bytes).map_err(|e| e.to_string())?;
    fs::write(&elf_path, &elf_bytes).map_err(|e| e.to_string())?;
    fs::write(&header_path, &header).map_err(|e| e.to_string())?;
    fs::write(&py_path, &py).map_err(|e| e.to_string())?;

    Ok(AotBundlePaths {
        dll_path: dll_path.display().to_string(),
        dll_bytes: dll_bytes.len(),
        obj_path: obj_path.display().to_string(),
        elf_path: elf_path.display().to_string(),
        header_path: header_path.display().to_string(),
        py_path: py_path.display().to_string(),
    })
}

#[derive(Debug, Clone)]
pub struct AotBundlePaths {
    pub dll_path: String,
    pub dll_bytes: usize,
    pub obj_path: String,
    pub elf_path: String,
    pub header_path: String,
    pub py_path: String,
}
