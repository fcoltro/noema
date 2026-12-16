use crate::ir::CombineOp;
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;

type VkResult = i32;
type VkBool32 = u32;
type VkFlags = u32;
type VkDeviceSize = u64;

type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandBuffer = *mut c_void;

type VkBuffer = u64;
type VkDeviceMemory = u64;
type VkShaderModule = u64;
type VkDescriptorSetLayout = u64;
type VkPipelineLayout = u64;
type VkPipeline = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkCommandPool = u64;
type VkFence = u64;
type VkPipelineCache = u64;

const VK_SUCCESS: VkResult = 0;

#[cfg(windows)]
mod vklib {
    use std::ffi::{CString, c_char, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    pub struct Lib(*mut c_void);
    impl Lib {
        pub fn open() -> Option<Self> {
            let n = CString::new("vulkan-1.dll").ok()?;
            let h = unsafe { LoadLibraryA(n.as_ptr()) };
            if h.is_null() { None } else { Some(Self(h)) }
        }
        pub unsafe fn sym(&self, name: &str) -> Option<*mut c_void> {
            let c = CString::new(name).ok()?;
            let p = unsafe { GetProcAddress(self.0, c.as_ptr()) };
            if p.is_null() { None } else { Some(p) }
        }
    }
    impl Drop for Lib {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { FreeLibrary(self.0); }
            }
        }
    }
}

#[cfg(unix)]
mod vklib {
    use std::ffi::{CString, c_char, c_int, c_void};

    const RTLD_NOW: c_int = 2;
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub struct Lib(*mut c_void);
    impl Lib {
        pub fn open() -> Option<Self> {
            for cand in ["libvulkan.so.1", "libvulkan.so", "libMoltenVK.dylib"] {
                if let Ok(n) = CString::new(cand) {
                    let h = unsafe { dlopen(n.as_ptr(), RTLD_NOW) };
                    if !h.is_null() {
                        return Some(Self(h));
                    }
                }
            }
            None
        }
        pub unsafe fn sym(&self, name: &str) -> Option<*mut c_void> {
            let c = CString::new(name).ok()?;
            let p = unsafe { dlsym(self.0, c.as_ptr()) };
            if p.is_null() { None } else { Some(p) }
        }
    }
    impl Drop for Lib {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { dlclose(self.0); }
            }
        }
    }
}

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    _pad: [u8; 768], // generous padding for limits + sparseProperties (actual total size is 824 bytes)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkQueueFamilyProperties {
    queue_flags: VkFlags,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryType {
    property_flags: VkFlags,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryHeap {
    size: VkDeviceSize,
    flags: VkFlags,
}

#[repr(C)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    size: VkDeviceSize,
    usage: VkFlags,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
struct VkMemoryRequirements {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memory_type_bits: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: VkDeviceSize,
    memory_type_index: u32,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: VkFlags,
    p_immutable_samplers: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: VkFlags,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    set_layout_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkFlags,
    module: VkShaderModule,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const c_void,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const VkFlags,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
}

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
}

type FnGetInstProc = unsafe extern "system" fn(VkInstance, *const c_char) -> *mut c_void;
type FnCreateInstance = unsafe extern "system" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
type FnDestroyInstance = unsafe extern "system" fn(VkInstance, *const c_void);
type FnEnumPhysDevs = unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
type FnGetPhysProps = unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
type FnGetPhysFeatures = unsafe extern "system" fn(VkPhysicalDevice, *mut [VkBool32; 55]);
type FnGetPhysQueueProps = unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type FnGetPhysMemProps = unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
type FnCreateDevice = unsafe extern "system" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult;
type FnDestroyDevice = unsafe extern "system" fn(VkDevice, *const c_void);
type FnGetDeviceQueue = unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue);
type FnCreateBuffer = unsafe extern "system" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult;
type FnDestroyBuffer = unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void);
type FnGetBufMemReqs = unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type FnAllocMem = unsafe extern "system" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult;
type FnFreeMem = unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void);
type FnBindBufMem = unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
type FnMapMem = unsafe extern "system" fn(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *mut *mut c_void) -> VkResult;
type FnUnmapMem = unsafe extern "system" fn(VkDevice, VkDeviceMemory);
type FnCreateShaderMod = unsafe extern "system" fn(VkDevice, *const VkShaderModuleCreateInfo, *const c_void, *mut VkShaderModule) -> VkResult;
type FnDestroyShaderMod = unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void);
type FnCreateDsl = unsafe extern "system" fn(VkDevice, *const VkDescriptorSetLayoutCreateInfo, *const c_void, *mut VkDescriptorSetLayout) -> VkResult;
type FnDestroyDsl = unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
type FnCreatePipeLayout = unsafe extern "system" fn(VkDevice, *const VkPipelineLayoutCreateInfo, *const c_void, *mut VkPipelineLayout) -> VkResult;
type FnDestroyPipeLayout = unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void);
type FnCreateCompPipes = unsafe extern "system" fn(VkDevice, VkPipelineCache, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult;
type FnDestroyPipe = unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void);
type FnCreateDescPool = unsafe extern "system" fn(VkDevice, *const VkDescriptorPoolCreateInfo, *const c_void, *mut VkDescriptorPool) -> VkResult;
type FnDestroyDescPool = unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void);
type FnAllocDescSets = unsafe extern "system" fn(VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult;
type FnUpdateDescSets = unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type FnCreateCmdPool = unsafe extern "system" fn(VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> VkResult;
type FnDestroyCmdPool = unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void);
type FnAllocCmdBufs = unsafe extern "system" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult;
type FnBeginCmdBuf = unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
type FnEndCmdBuf = unsafe extern "system" fn(VkCommandBuffer) -> VkResult;
type FnCmdBindPipe = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline);
type FnCmdBindDescSets = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, *const u32);
type FnCmdPushConsts = unsafe extern "system" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
type FnCmdDispatch = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);
type FnCreateFence = unsafe extern "system" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> VkResult;
type FnDestroyFence = unsafe extern "system" fn(VkDevice, VkFence, *const c_void);
type FnQueueSubmit = unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
type FnWaitFences = unsafe extern "system" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;

/// Zero-dependency cross-vendor **Vulkan Compute Runtime** (`vulkan-1.dll` / `libvulkan.so.1`)!
/// Executes NOEMA's raw binary SPIR-V 1.0 compute shaders directly on AMD, Intel, Apple, or NVIDIA GPUs.
pub struct VulkanComputeRuntime {
    _lib: vklib::Lib,
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    queue_family: u32,
    mem_props: VkPhysicalDeviceMemoryProperties,
    pub device_name: String,
    pub supports_int64: bool,
    vk_destroy_instance: FnDestroyInstance,
    vk_destroy_device: FnDestroyDevice,
    vk_create_buffer: FnCreateBuffer,
    vk_destroy_buffer: FnDestroyBuffer,
    vk_get_buf_reqs: FnGetBufMemReqs,
    vk_alloc_mem: FnAllocMem,
    vk_free_mem: FnFreeMem,
    vk_bind_buf_mem: FnBindBufMem,
    vk_map_mem: FnMapMem,
    vk_unmap_mem: FnUnmapMem,
    vk_create_shader: FnCreateShaderMod,
    vk_destroy_shader: FnDestroyShaderMod,
    vk_create_dsl: FnCreateDsl,
    vk_destroy_dsl: FnDestroyDsl,
    vk_create_pl: FnCreatePipeLayout,
    vk_destroy_pl: FnDestroyPipeLayout,
    vk_create_pipe: FnCreateCompPipes,
    vk_destroy_pipe: FnDestroyPipe,
    vk_create_dpool: FnCreateDescPool,
    vk_destroy_dpool: FnDestroyDescPool,
    vk_alloc_dsets: FnAllocDescSets,
    vk_update_dsets: FnUpdateDescSets,
    vk_create_cpool: FnCreateCmdPool,
    vk_destroy_cpool: FnDestroyCmdPool,
    vk_alloc_cbufs: FnAllocCmdBufs,
    vk_begin_cbuf: FnBeginCmdBuf,
    vk_end_cbuf: FnEndCmdBuf,
    vk_cmd_bind_pipe: FnCmdBindPipe,
    vk_cmd_bind_dsets: FnCmdBindDescSets,
    vk_cmd_push: FnCmdPushConsts,
    vk_cmd_dispatch: FnCmdDispatch,
    vk_create_fence: FnCreateFence,
    vk_destroy_fence: FnDestroyFence,
    vk_queue_submit: FnQueueSubmit,
    vk_wait_fences: FnWaitFences,
}

macro_rules! load_vk {
    ($get_proc:expr, $inst:expr, $name:expr, $ty:ty) => {{
        let cname = CString::new($name).unwrap();
        let p = unsafe { ($get_proc)($inst, cname.as_ptr()) };
        if p.is_null() {
            return Err(format!("missing Vulkan symbol {}", $name));
        }
        unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
    }};
}

impl VulkanComputeRuntime {
    pub fn try_init() -> Result<Self, String> {
        let lib = vklib::Lib::open().ok_or("vulkan-1.dll / libvulkan.so not found")?;
        let get_proc_ptr = unsafe { lib.sym("vkGetInstanceProcAddr") }
            .ok_or("missing vkGetInstanceProcAddr")?;
        let get_proc: FnGetInstProc = unsafe { std::mem::transmute(get_proc_ptr) };

        let vk_create_instance = load_vk!(get_proc, ptr::null_mut(), "vkCreateInstance", FnCreateInstance);
        let app_name = CString::new("NOEMA").unwrap();
        let app_info = VkApplicationInfo {
            s_type: 0,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr(),
            application_version: 1,
            p_engine_name: app_name.as_ptr(),
            engine_version: 1,
            api_version: (1 << 22) | (1 << 12), // Vulkan 1.1
        };
        let ici = VkInstanceCreateInfo {
            s_type: 1,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut instance: VkInstance = ptr::null_mut();
        let rc = unsafe { vk_create_instance(&ici, ptr::null(), &mut instance) };
        if rc != VK_SUCCESS || instance.is_null() {
            return Err(format!("vkCreateInstance failed: {rc}"));
        }

        let vk_destroy_instance = load_vk!(get_proc, instance, "vkDestroyInstance", FnDestroyInstance);
        let vk_enum_phys = load_vk!(get_proc, instance, "vkEnumeratePhysicalDevices", FnEnumPhysDevs);
        let vk_get_props = load_vk!(get_proc, instance, "vkGetPhysicalDeviceProperties", FnGetPhysProps);
        let vk_get_feats = load_vk!(get_proc, instance, "vkGetPhysicalDeviceFeatures", FnGetPhysFeatures);
        let vk_get_qprops = load_vk!(get_proc, instance, "vkGetPhysicalDeviceQueueFamilyProperties", FnGetPhysQueueProps);
        let vk_get_mprops = load_vk!(get_proc, instance, "vkGetPhysicalDeviceMemoryProperties", FnGetPhysMemProps);
        let vk_create_device = load_vk!(get_proc, instance, "vkCreateDevice", FnCreateDevice);

        let mut dev_count = 0u32;
        unsafe { vk_enum_phys(instance, &mut dev_count, ptr::null_mut()) };
        if dev_count == 0 {
            unsafe { vk_destroy_instance(instance, ptr::null()) };
            return Err("no Vulkan GPUs found".into());
        }
        let mut phys_devs = vec![ptr::null_mut(); dev_count as usize];
        unsafe { vk_enum_phys(instance, &mut dev_count, phys_devs.as_mut_ptr()) };
        let phys = phys_devs[0];

        let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
        unsafe { vk_get_props(phys, &mut props) };
        let device_name = unsafe {
            CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .trim()
                .to_string()
        };

        let mut qcount = 0u32;
        unsafe { vk_get_qprops(phys, &mut qcount, ptr::null_mut()) };
        let mut qprops = vec![
            VkQueueFamilyProperties {
                queue_flags: 0,
                queue_count: 0,
                timestamp_valid_bits: 0,
                min_image_transfer_granularity: [0; 3],
            };
            qcount as usize
        ];
        unsafe { vk_get_qprops(phys, &mut qcount, qprops.as_mut_ptr()) };
        let queue_family = qprops
            .iter()
            .position(|q| (q.queue_flags & 0x02) != 0)
            .ok_or("no Vulkan compute queue family")? as u32;

        let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
        unsafe { vk_get_mprops(phys, &mut mem_props) };

        let mut supported_feats = [0u32; 55];
        unsafe { vk_get_feats(phys, &mut supported_feats) };
        let supports_int64 = supported_feats[40] != 0; // VkPhysicalDeviceFeatures::shaderInt64
        let mut enabled_feats = [0u32; 55];
        if supports_int64 {
            enabled_feats[40] = 1;
        }

        let prio = 1.0f32;
        let qci = VkDeviceQueueCreateInfo {
            s_type: 2,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: queue_family,
            queue_count: 1,
            p_queue_priorities: &prio,
        };
        let dci = VkDeviceCreateInfo {
            s_type: 3,
            p_next: ptr::null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &qci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: if supports_int64 {
                enabled_feats.as_ptr() as *const c_void
            } else {
                ptr::null()
            },
        };
        let mut device: VkDevice = ptr::null_mut();
        let rd = unsafe { vk_create_device(phys, &dci, ptr::null(), &mut device) };
        if rd != VK_SUCCESS || device.is_null() {
            unsafe { vk_destroy_instance(instance, ptr::null()) };
            return Err(format!("vkCreateDevice failed: {rd}"));
        }

        let vk_destroy_device = load_vk!(get_proc, instance, "vkDestroyDevice", FnDestroyDevice);
        let vk_get_queue = load_vk!(get_proc, instance, "vkGetDeviceQueue", FnGetDeviceQueue);
        let mut queue: VkQueue = ptr::null_mut();
        unsafe { vk_get_queue(device, queue_family, 0, &mut queue) };

        Ok(Self {
            _lib: lib,
            instance,
            device,
            queue,
            queue_family,
            mem_props,
            device_name,
            supports_int64,
            vk_destroy_instance,
            vk_destroy_device,
            vk_create_buffer: load_vk!(get_proc, instance, "vkCreateBuffer", FnCreateBuffer),
            vk_destroy_buffer: load_vk!(get_proc, instance, "vkDestroyBuffer", FnDestroyBuffer),
            vk_get_buf_reqs: load_vk!(get_proc, instance, "vkGetBufferMemoryRequirements", FnGetBufMemReqs),
            vk_alloc_mem: load_vk!(get_proc, instance, "vkAllocateMemory", FnAllocMem),
            vk_free_mem: load_vk!(get_proc, instance, "vkFreeMemory", FnFreeMem),
            vk_bind_buf_mem: load_vk!(get_proc, instance, "vkBindBufferMemory", FnBindBufMem),
            vk_map_mem: load_vk!(get_proc, instance, "vkMapMemory", FnMapMem),
            vk_unmap_mem: load_vk!(get_proc, instance, "vkUnmapMemory", FnUnmapMem),
            vk_create_shader: load_vk!(get_proc, instance, "vkCreateShaderModule", FnCreateShaderMod),
            vk_destroy_shader: load_vk!(get_proc, instance, "vkDestroyShaderModule", FnDestroyShaderMod),
            vk_create_dsl: load_vk!(get_proc, instance, "vkCreateDescriptorSetLayout", FnCreateDsl),
            vk_destroy_dsl: load_vk!(get_proc, instance, "vkDestroyDescriptorSetLayout", FnDestroyDsl),
            vk_create_pl: load_vk!(get_proc, instance, "vkCreatePipelineLayout", FnCreatePipeLayout),
            vk_destroy_pl: load_vk!(get_proc, instance, "vkDestroyPipelineLayout", FnDestroyPipeLayout),
            vk_create_pipe: load_vk!(get_proc, instance, "vkCreateComputePipelines", FnCreateCompPipes),
            vk_destroy_pipe: load_vk!(get_proc, instance, "vkDestroyPipeline", FnDestroyPipe),
            vk_create_dpool: load_vk!(get_proc, instance, "vkCreateDescriptorPool", FnCreateDescPool),
            vk_destroy_dpool: load_vk!(get_proc, instance, "vkDestroyDescriptorPool", FnDestroyDescPool),
            vk_alloc_dsets: load_vk!(get_proc, instance, "vkAllocateDescriptorSets", FnAllocDescSets),
            vk_update_dsets: load_vk!(get_proc, instance, "vkUpdateDescriptorSets", FnUpdateDescSets),
            vk_create_cpool: load_vk!(get_proc, instance, "vkCreateCommandPool", FnCreateCmdPool),
            vk_destroy_cpool: load_vk!(get_proc, instance, "vkDestroyCommandPool", FnDestroyCmdPool),
            vk_alloc_cbufs: load_vk!(get_proc, instance, "vkAllocateCommandBuffers", FnAllocCmdBufs),
            vk_begin_cbuf: load_vk!(get_proc, instance, "vkBeginCommandBuffer", FnBeginCmdBuf),
            vk_end_cbuf: load_vk!(get_proc, instance, "vkEndCommandBuffer", FnEndCmdBuf),
            vk_cmd_bind_pipe: load_vk!(get_proc, instance, "vkCmdBindPipeline", FnCmdBindPipe),
            vk_cmd_bind_dsets: load_vk!(get_proc, instance, "vkCmdBindDescriptorSets", FnCmdBindDescSets),
            vk_cmd_push: load_vk!(get_proc, instance, "vkCmdPushConstants", FnCmdPushConsts),
            vk_cmd_dispatch: load_vk!(get_proc, instance, "vkCmdDispatch", FnCmdDispatch),
            vk_create_fence: load_vk!(get_proc, instance, "vkCreateFence", FnCreateFence),
            vk_destroy_fence: load_vk!(get_proc, instance, "vkDestroyFence", FnDestroyFence),
            vk_queue_submit: load_vk!(get_proc, instance, "vkQueueSubmit", FnQueueSubmit),
            vk_wait_fences: load_vk!(get_proc, instance, "vkWaitForFences", FnWaitFences),
        })
    }

    fn find_host_mem_type(&self, type_bits: u32) -> Result<u32, String> {
        let needed = 0x06; // HOST_VISIBLE | HOST_COHERENT
        for i in 0..self.mem_props.memory_type_count {
            if (type_bits & (1 << i)) != 0
                && (self.mem_props.memory_types[i as usize].property_flags & needed) == needed
            {
                return Ok(i);
            }
        }
        Err("no HOST_VISIBLE|HOST_COHERENT Vulkan memory type".into())
    }

    fn create_host_ssbo(&self, bytes: usize) -> Result<(VkBuffer, VkDeviceMemory), String> {
        let bci = VkBufferCreateInfo {
            s_type: 12,
            p_next: ptr::null(),
            flags: 0,
            size: bytes.max(16) as u64,
            usage: 0x20, // STORAGE_BUFFER
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buf: VkBuffer = 0;
        let rc = unsafe { (self.vk_create_buffer)(self.device, &bci, ptr::null(), &mut buf) };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateBuffer failed: {rc}"));
        }
        let mut reqs = VkMemoryRequirements { size: 0, alignment: 0, memory_type_bits: 0 };
        unsafe { (self.vk_get_buf_reqs)(self.device, buf, &mut reqs) };
        let mem_idx = self.find_host_mem_type(reqs.memory_type_bits)?;
        let mai = VkMemoryAllocateInfo {
            s_type: 5,
            p_next: ptr::null(),
            allocation_size: reqs.size,
            memory_type_index: mem_idx,
        };
        let mut mem: VkDeviceMemory = 0;
        let ra = unsafe { (self.vk_alloc_mem)(self.device, &mai, ptr::null(), &mut mem) };
        if ra != VK_SUCCESS {
            unsafe { (self.vk_destroy_buffer)(self.device, buf, ptr::null()) };
            return Err(format!("vkAllocateMemory failed: {ra}"));
        }
        let rb = unsafe { (self.vk_bind_buf_mem)(self.device, buf, mem, 0) };
        if rb != VK_SUCCESS {
            unsafe {
                (self.vk_free_mem)(self.device, mem, ptr::null());
                (self.vk_destroy_buffer)(self.device, buf, ptr::null());
            }
            return Err(format!("vkBindBufferMemory failed: {rb}"));
        }
        Ok((buf, mem))
    }

    /// Execute a NOEMA SPIR-V 1.0 `ArrayMapF32` compute shader LIVE on the Vulkan GPU!
    pub fn run_spirv_map_f32(&self, spv_words: &[u32], input: &[f32], p0: f32) -> Result<Vec<f32>, String> {
        let n = input.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let byte_size = n * 4;
        let (buf_in, mem_in) = self.create_host_ssbo(byte_size)?;
        let (buf_out, mem_out) = self.create_host_ssbo(byte_size)?;

        // Upload input via coherent mapped memory
        let mut mapped: *mut c_void = ptr::null_mut();
        unsafe {
            (self.vk_map_mem)(self.device, mem_in, 0, byte_size as u64, 0, &mut mapped);
            ptr::copy_nonoverlapping(input.as_ptr() as *const u8, mapped as *mut u8, byte_size);
            (self.vk_unmap_mem)(self.device, mem_in);
        }

        // ShaderModule from raw NOEMA SPIR-V words!
        let smci = VkShaderModuleCreateInfo {
            s_type: 16,
            p_next: ptr::null(),
            flags: 0,
            code_size: spv_words.len() * 4,
            p_code: spv_words.as_ptr(),
        };
        let mut shader: VkShaderModule = 0;
        let rsm = unsafe { (self.vk_create_shader)(self.device, &smci, ptr::null(), &mut shader) };
        if rsm != VK_SUCCESS {
            return Err(format!("vkCreateShaderModule failed (invalid SPIR-V?): {rsm}"));
        }

        // DescriptorSetLayout (2 SSBO bindings: 0=in, 1=out)
        let bindings = [
            VkDescriptorSetLayoutBinding { binding: 0, descriptor_type: 7, descriptor_count: 1, stage_flags: 0x20, p_immutable_samplers: ptr::null() },
            VkDescriptorSetLayoutBinding { binding: 1, descriptor_type: 7, descriptor_count: 1, stage_flags: 0x20, p_immutable_samplers: ptr::null() },
        ];
        let dslci = VkDescriptorSetLayoutCreateInfo {
            s_type: 32,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 2,
            p_bindings: bindings.as_ptr(),
        };
        let mut dsl: VkDescriptorSetLayout = 0;
        unsafe { (self.vk_create_dsl)(self.device, &dslci, ptr::null(), &mut dsl) };

        let pcr = VkPushConstantRange { stage_flags: 0x20, offset: 0, size: 8 };
        let plci = VkPipelineLayoutCreateInfo {
            s_type: 30,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &dsl,
            push_constant_range_count: 1,
            p_push_constant_ranges: &pcr,
        };
        let mut pipe_layout: VkPipelineLayout = 0;
        unsafe { (self.vk_create_pl)(self.device, &plci, ptr::null(), &mut pipe_layout) };

        let entry = CString::new("main").unwrap();
        let cpci = VkComputePipelineCreateInfo {
            s_type: 29,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: 18,
                p_next: ptr::null(),
                flags: 0,
                stage: 0x20,
                module: shader,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = 0;
        let rcp = unsafe { (self.vk_create_pipe)(self.device, 0, 1, &cpci, ptr::null(), &mut pipeline) };
        if rcp != VK_SUCCESS {
            return Err(format!("vkCreateComputePipelines failed: {rcp}"));
        }

        let ps = VkDescriptorPoolSize { ty: 7, descriptor_count: 2 };
        let dpci = VkDescriptorPoolCreateInfo { s_type: 33, p_next: ptr::null(), flags: 0, max_sets: 1, pool_size_count: 1, p_pool_sizes: &ps };
        let mut dpool: VkDescriptorPool = 0;
        unsafe { (self.vk_create_dpool)(self.device, &dpci, ptr::null(), &mut dpool) };

        let dsai = VkDescriptorSetAllocateInfo { s_type: 34, p_next: ptr::null(), descriptor_pool: dpool, descriptor_set_count: 1, p_set_layouts: &dsl };
        let mut dset: VkDescriptorSet = 0;
        unsafe { (self.vk_alloc_dsets)(self.device, &dsai, &mut dset) };

        let bi_in = VkDescriptorBufferInfo { buffer: buf_in, offset: 0, range: byte_size as u64 };
        let bi_out = VkDescriptorBufferInfo { buffer: buf_out, offset: 0, range: byte_size as u64 };
        let writes = [
            VkWriteDescriptorSet { s_type: 35, p_next: ptr::null(), dst_set: dset, dst_binding: 0, dst_array_element: 0, descriptor_count: 1, descriptor_type: 7, p_image_info: ptr::null(), p_buffer_info: &bi_in, p_texel_buffer_view: ptr::null() },
            VkWriteDescriptorSet { s_type: 35, p_next: ptr::null(), dst_set: dset, dst_binding: 1, dst_array_element: 0, descriptor_count: 1, descriptor_type: 7, p_image_info: ptr::null(), p_buffer_info: &bi_out, p_texel_buffer_view: ptr::null() },
        ];
        unsafe { (self.vk_update_dsets)(self.device, 2, writes.as_ptr(), 0, ptr::null()) };

        let cp_ci = VkCommandPoolCreateInfo { s_type: 39, p_next: ptr::null(), flags: 0, queue_family_index: self.queue_family };
        let mut cpool: VkCommandPool = 0;
        unsafe { (self.vk_create_cpool)(self.device, &cp_ci, ptr::null(), &mut cpool) };

        let cb_ai = VkCommandBufferAllocateInfo { s_type: 40, p_next: ptr::null(), command_pool: cpool, level: 0, command_buffer_count: 1 };
        let mut cbuf: VkCommandBuffer = ptr::null_mut();
        unsafe { (self.vk_alloc_cbufs)(self.device, &cb_ai, &mut cbuf) };

        let cbi = VkCommandBufferBeginInfo { s_type: 42, p_next: ptr::null(), flags: 1, p_inheritance_info: ptr::null() };
        #[repr(C)]
        struct PushData { len: u32, p0: f32 }
        let push = PushData { len: n as u32, p0 };
        let groups_x = ((n + 255) / 256) as u32;

        unsafe {
            (self.vk_begin_cbuf)(cbuf, &cbi);
            (self.vk_cmd_bind_pipe)(cbuf, 1, pipeline);
            (self.vk_cmd_bind_dsets)(cbuf, 1, pipe_layout, 0, 1, &dset, 0, ptr::null());
            (self.vk_cmd_push)(cbuf, pipe_layout, 0x20, 0, 8, &push as *const _ as *const c_void);
            (self.vk_cmd_dispatch)(cbuf, groups_x, 1, 1);
            (self.vk_end_cbuf)(cbuf);
        }

        let fci = VkFenceCreateInfo { s_type: 8, p_next: ptr::null(), flags: 0 };
        let mut fence: VkFence = 0;
        unsafe { (self.vk_create_fence)(self.device, &fci, ptr::null(), &mut fence) };

        let si = VkSubmitInfo {
            s_type: 4,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cbuf,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        let rsub = unsafe { (self.vk_queue_submit)(self.queue, 1, &si, fence) };
        if rsub != VK_SUCCESS {
            return Err(format!("vkQueueSubmit failed: {rsub}"));
        }
        unsafe { (self.vk_wait_fences)(self.device, 1, &fence, 1, u64::MAX) };

        // Read back GPU results
        let mut out = vec![0.0f32; n];
        unsafe {
            let mut mptr: *mut c_void = ptr::null_mut();
            (self.vk_map_mem)(self.device, mem_out, 0, byte_size as u64, 0, &mut mptr);
            ptr::copy_nonoverlapping(mptr as *const u8, out.as_mut_ptr() as *mut u8, byte_size);
            (self.vk_unmap_mem)(self.device, mem_out);

            (self.vk_destroy_fence)(self.device, fence, ptr::null());
            (self.vk_destroy_cpool)(self.device, cpool, ptr::null());
            (self.vk_destroy_dpool)(self.device, dpool, ptr::null());
            (self.vk_destroy_pipe)(self.device, pipeline, ptr::null());
            (self.vk_destroy_pl)(self.device, pipe_layout, ptr::null());
            (self.vk_destroy_dsl)(self.device, dsl, ptr::null());
            (self.vk_destroy_shader)(self.device, shader, ptr::null());
            (self.vk_destroy_buffer)(self.device, buf_in, ptr::null());
            (self.vk_free_mem)(self.device, mem_in, ptr::null());
            (self.vk_destroy_buffer)(self.device, buf_out, ptr::null());
            (self.vk_free_mem)(self.device, mem_out, ptr::null());
        }
        Ok(out)
    }

    /// Execute a NOEMA SPIR-V 1.0 64-bit (`OpCapability Int64`) workgroup-parallel `ArrayFold`
    /// compute shader LIVE on the Vulkan GPU and combine per-workgroup partial reductions!
    pub fn run_spirv_array_fold(
        &self,
        spv_words: &[u32],
        input: &[i64],
        init: i64,
        combine: CombineOp,
        p0: i64,
        p1: i64,
    ) -> Result<i64, String> {
        if !self.supports_int64 {
            return Err("Vulkan physical device does not expose shaderInt64".into());
        }
        let n = input.len();
        if n == 0 {
            return Ok(init);
        }
        let groups_x = ((n + 255) / 256) as u32;
        let in_bytes = n * 8;
        let out_bytes = (groups_x as usize) * 8;
        let (buf_in, mem_in) = self.create_host_ssbo(in_bytes)?;
        let (buf_out, mem_out) = self.create_host_ssbo(out_bytes)?;

        unsafe {
            let mut mapped: *mut c_void = ptr::null_mut();
            (self.vk_map_mem)(self.device, mem_in, 0, in_bytes as u64, 0, &mut mapped);
            ptr::copy_nonoverlapping(input.as_ptr() as *const u8, mapped as *mut u8, in_bytes);
            (self.vk_unmap_mem)(self.device, mem_in);
        }

        let smci = VkShaderModuleCreateInfo {
            s_type: 16,
            p_next: ptr::null(),
            flags: 0,
            code_size: spv_words.len() * 4,
            p_code: spv_words.as_ptr(),
        };
        let mut shader: VkShaderModule = 0;
        let rsm = unsafe { (self.vk_create_shader)(self.device, &smci, ptr::null(), &mut shader) };
        if rsm != VK_SUCCESS {
            return Err(format!("vkCreateShaderModule(ArrayFold) failed: {rsm}"));
        }

        let bindings = [
            VkDescriptorSetLayoutBinding { binding: 0, descriptor_type: 7, descriptor_count: 1, stage_flags: 0x20, p_immutable_samplers: ptr::null() },
            VkDescriptorSetLayoutBinding { binding: 1, descriptor_type: 7, descriptor_count: 1, stage_flags: 0x20, p_immutable_samplers: ptr::null() },
        ];
        let dslci = VkDescriptorSetLayoutCreateInfo { s_type: 32, p_next: ptr::null(), flags: 0, binding_count: 2, p_bindings: bindings.as_ptr() };
        let mut dsl: VkDescriptorSetLayout = 0;
        unsafe { (self.vk_create_dsl)(self.device, &dslci, ptr::null(), &mut dsl) };

        let pcr = VkPushConstantRange { stage_flags: 0x20, offset: 0, size: 24 };
        let plci = VkPipelineLayoutCreateInfo { s_type: 30, p_next: ptr::null(), flags: 0, set_layout_count: 1, p_set_layouts: &dsl, push_constant_range_count: 1, p_push_constant_ranges: &pcr };
        let mut pipe_layout: VkPipelineLayout = 0;
        unsafe { (self.vk_create_pl)(self.device, &plci, ptr::null(), &mut pipe_layout) };

        let entry = CString::new("main").unwrap();
        let cpci = VkComputePipelineCreateInfo {
            s_type: 29,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: 18,
                p_next: ptr::null(),
                flags: 0,
                stage: 0x20,
                module: shader,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = 0;
        let rcp = unsafe { (self.vk_create_pipe)(self.device, 0, 1, &cpci, ptr::null(), &mut pipeline) };
        if rcp != VK_SUCCESS {
            return Err(format!("vkCreateComputePipelines(ArrayFold) failed: {rcp}"));
        }

        let ps = VkDescriptorPoolSize { ty: 7, descriptor_count: 2 };
        let dpci = VkDescriptorPoolCreateInfo { s_type: 33, p_next: ptr::null(), flags: 0, max_sets: 1, pool_size_count: 1, p_pool_sizes: &ps };
        let mut dpool: VkDescriptorPool = 0;
        unsafe { (self.vk_create_dpool)(self.device, &dpci, ptr::null(), &mut dpool) };

        let dsai = VkDescriptorSetAllocateInfo { s_type: 34, p_next: ptr::null(), descriptor_pool: dpool, descriptor_set_count: 1, p_set_layouts: &dsl };
        let mut dset: VkDescriptorSet = 0;
        unsafe { (self.vk_alloc_dsets)(self.device, &dsai, &mut dset) };

        let bi_in = VkDescriptorBufferInfo { buffer: buf_in, offset: 0, range: in_bytes as u64 };
        let bi_out = VkDescriptorBufferInfo { buffer: buf_out, offset: 0, range: out_bytes as u64 };
        let writes = [
            VkWriteDescriptorSet { s_type: 35, p_next: ptr::null(), dst_set: dset, dst_binding: 0, dst_array_element: 0, descriptor_count: 1, descriptor_type: 7, p_image_info: ptr::null(), p_buffer_info: &bi_in, p_texel_buffer_view: ptr::null() },
            VkWriteDescriptorSet { s_type: 35, p_next: ptr::null(), dst_set: dset, dst_binding: 1, dst_array_element: 0, descriptor_count: 1, descriptor_type: 7, p_image_info: ptr::null(), p_buffer_info: &bi_out, p_texel_buffer_view: ptr::null() },
        ];
        unsafe { (self.vk_update_dsets)(self.device, 2, writes.as_ptr(), 0, ptr::null()) };

        let cp_ci = VkCommandPoolCreateInfo { s_type: 39, p_next: ptr::null(), flags: 0, queue_family_index: self.queue_family };
        let mut cpool: VkCommandPool = 0;
        unsafe { (self.vk_create_cpool)(self.device, &cp_ci, ptr::null(), &mut cpool) };

        let cb_ai = VkCommandBufferAllocateInfo { s_type: 40, p_next: ptr::null(), command_pool: cpool, level: 0, command_buffer_count: 1 };
        let mut cbuf: VkCommandBuffer = ptr::null_mut();
        unsafe { (self.vk_alloc_cbufs)(self.device, &cb_ai, &mut cbuf) };

        #[repr(C)]
        struct FoldPush { len: u32, pad: u32, p0: i64, p1: i64 }
        let push = FoldPush { len: n as u32, pad: 0, p0, p1 };
        let cbi = VkCommandBufferBeginInfo { s_type: 42, p_next: ptr::null(), flags: 1, p_inheritance_info: ptr::null() };
        unsafe {
            (self.vk_begin_cbuf)(cbuf, &cbi);
            (self.vk_cmd_bind_pipe)(cbuf, 1, pipeline);
            (self.vk_cmd_bind_dsets)(cbuf, 1, pipe_layout, 0, 1, &dset, 0, ptr::null());
            (self.vk_cmd_push)(cbuf, pipe_layout, 0x20, 0, 24, &push as *const _ as *const c_void);
            (self.vk_cmd_dispatch)(cbuf, groups_x, 1, 1);
            (self.vk_end_cbuf)(cbuf);
        }

        let fci = VkFenceCreateInfo { s_type: 8, p_next: ptr::null(), flags: 0 };
        let mut fence: VkFence = 0;
        unsafe { (self.vk_create_fence)(self.device, &fci, ptr::null(), &mut fence) };
        let si = VkSubmitInfo { s_type: 4, p_next: ptr::null(), wait_semaphore_count: 0, p_wait_semaphores: ptr::null(), p_wait_dst_stage_mask: ptr::null(), command_buffer_count: 1, p_command_buffers: &cbuf, signal_semaphore_count: 0, p_signal_semaphores: ptr::null() };
        let rsub = unsafe { (self.vk_queue_submit)(self.queue, 1, &si, fence) };
        if rsub != VK_SUCCESS {
            return Err(format!("vkQueueSubmit(ArrayFold) failed: {rsub}"));
        }
        unsafe { (self.vk_wait_fences)(self.device, 1, &fence, 1, u64::MAX) };

        let mut partials = vec![0i64; groups_x as usize];
        unsafe {
            let mut mptr: *mut c_void = ptr::null_mut();
            (self.vk_map_mem)(self.device, mem_out, 0, out_bytes as u64, 0, &mut mptr);
            ptr::copy_nonoverlapping(mptr as *const u8, partials.as_mut_ptr() as *mut u8, out_bytes);
            (self.vk_unmap_mem)(self.device, mem_out);

            (self.vk_destroy_fence)(self.device, fence, ptr::null());
            (self.vk_destroy_cpool)(self.device, cpool, ptr::null());
            (self.vk_destroy_dpool)(self.device, dpool, ptr::null());
            (self.vk_destroy_pipe)(self.device, pipeline, ptr::null());
            (self.vk_destroy_pl)(self.device, pipe_layout, ptr::null());
            (self.vk_destroy_dsl)(self.device, dsl, ptr::null());
            (self.vk_destroy_shader)(self.device, shader, ptr::null());
            (self.vk_destroy_buffer)(self.device, buf_in, ptr::null());
            (self.vk_free_mem)(self.device, mem_in, ptr::null());
            (self.vk_destroy_buffer)(self.device, buf_out, ptr::null());
            (self.vk_free_mem)(self.device, mem_out, ptr::null());
        }

        let mut acc = init;
        for v in partials {
            acc = match combine {
                CombineOp::Add => acc.wrapping_add(v),
                CombineOp::Xor => acc ^ v,
                CombineOp::BitOr => acc | v,
                CombineOp::BitAnd => acc & v,
                CombineOp::MinS => acc.min(v),
                CombineOp::MaxS => acc.max(v),
            };
        }
        Ok(acc)
    }

    /// Execute NOEMA's universal SPIR-V 1.0 packed INT8 `GemmI8` compute shader (`C[M,N] = W[M,K] * X[N,K]^T`)
    /// LIVE on any Vulkan 1.0+ GPU (AMD, Intel, Apple MoltenVK, or NVIDIA)!
    pub fn run_spirv_gemm_i8(
        &self,
        spv_words: &[u32],
        w: &[i8],
        x: &[i8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<i32>, String> {
        if k % 4 != 0 || w.len() != m * k || x.len() != n * k {
            return Err("run_spirv_gemm_i8 requires K % 4 == 0 and matching W[M,K], X[N,K]".into());
        }
        let w_bytes = w.len();
        let x_bytes = x.len();
        let c_bytes = m * n * 4;
        let (buf_w, mem_w) = self.create_host_ssbo(w_bytes)?;
        let (buf_x, mem_x) = self.create_host_ssbo(x_bytes)?;
        let (buf_c, mem_c) = self.create_host_ssbo(c_bytes)?;

        unsafe {
            let mut mp: *mut c_void = ptr::null_mut();
            (self.vk_map_mem)(self.device, mem_w, 0, w_bytes as u64, 0, &mut mp);
            ptr::copy_nonoverlapping(w.as_ptr() as *const u8, mp as *mut u8, w_bytes);
            (self.vk_unmap_mem)(self.device, mem_w);

            (self.vk_map_mem)(self.device, mem_x, 0, x_bytes as u64, 0, &mut mp);
            ptr::copy_nonoverlapping(x.as_ptr() as *const u8, mp as *mut u8, x_bytes);
            (self.vk_unmap_mem)(self.device, mem_x);
        }

        let smci = VkShaderModuleCreateInfo { s_type: 16, p_next: ptr::null(), flags: 0, code_size: spv_words.len() * 4, p_code: spv_words.as_ptr() };
        let mut shader: VkShaderModule = 0;
        let rsm = unsafe { (self.vk_create_shader)(self.device, &smci, ptr::null(), &mut shader) };
        if rsm != VK_SUCCESS {
            return Err(format!("vkCreateShaderModule(GemmI8) failed: {rsm}"));
        }

        let bindings = [
            VkDescriptorSetLayoutBinding { binding: 0, descriptor_type: 7, descriptor_count: 1, stage_flags: 0x20, p_immutable_samplers: ptr::null() },
            VkDescriptorSetLayoutBinding { binding: 1, descriptor_type: 7, descriptor_count: 1, stage_flags: 0x20, p_immutable_samplers: ptr::null() },
            VkDescriptorSetLayoutBinding { binding: 2, descriptor_type: 7, descriptor_count: 1, stage_flags: 0x20, p_immutable_samplers: ptr::null() },
        ];
        let dslci = VkDescriptorSetLayoutCreateInfo { s_type: 32, p_next: ptr::null(), flags: 0, binding_count: 3, p_bindings: bindings.as_ptr() };
        let mut dsl: VkDescriptorSetLayout = 0;
        unsafe { (self.vk_create_dsl)(self.device, &dslci, ptr::null(), &mut dsl) };

        let pcr = VkPushConstantRange { stage_flags: 0x20, offset: 0, size: 12 };
        let plci = VkPipelineLayoutCreateInfo { s_type: 30, p_next: ptr::null(), flags: 0, set_layout_count: 1, p_set_layouts: &dsl, push_constant_range_count: 1, p_push_constant_ranges: &pcr };
        let mut pipe_layout: VkPipelineLayout = 0;
        unsafe { (self.vk_create_pl)(self.device, &plci, ptr::null(), &mut pipe_layout) };

        let entry = CString::new("main").unwrap();
        let cpci = VkComputePipelineCreateInfo {
            s_type: 29,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: 18,
                p_next: ptr::null(),
                flags: 0,
                stage: 0x20,
                module: shader,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = 0;
        let rcp = unsafe { (self.vk_create_pipe)(self.device, 0, 1, &cpci, ptr::null(), &mut pipeline) };
        if rcp != VK_SUCCESS {
            return Err(format!("vkCreateComputePipelines(GemmI8) failed: {rcp}"));
        }

        let ps = VkDescriptorPoolSize { ty: 7, descriptor_count: 3 };
        let dpci = VkDescriptorPoolCreateInfo { s_type: 33, p_next: ptr::null(), flags: 0, max_sets: 1, pool_size_count: 1, p_pool_sizes: &ps };
        let mut dpool: VkDescriptorPool = 0;
        unsafe { (self.vk_create_dpool)(self.device, &dpci, ptr::null(), &mut dpool) };

        let dsai = VkDescriptorSetAllocateInfo { s_type: 34, p_next: ptr::null(), descriptor_pool: dpool, descriptor_set_count: 1, p_set_layouts: &dsl };
        let mut dset: VkDescriptorSet = 0;
        unsafe { (self.vk_alloc_dsets)(self.device, &dsai, &mut dset) };

        let bi_w = VkDescriptorBufferInfo { buffer: buf_w, offset: 0, range: w_bytes as u64 };
        let bi_x = VkDescriptorBufferInfo { buffer: buf_x, offset: 0, range: x_bytes as u64 };
        let bi_c = VkDescriptorBufferInfo { buffer: buf_c, offset: 0, range: c_bytes as u64 };
        let writes = [
            VkWriteDescriptorSet { s_type: 35, p_next: ptr::null(), dst_set: dset, dst_binding: 0, dst_array_element: 0, descriptor_count: 1, descriptor_type: 7, p_image_info: ptr::null(), p_buffer_info: &bi_w, p_texel_buffer_view: ptr::null() },
            VkWriteDescriptorSet { s_type: 35, p_next: ptr::null(), dst_set: dset, dst_binding: 1, dst_array_element: 0, descriptor_count: 1, descriptor_type: 7, p_image_info: ptr::null(), p_buffer_info: &bi_x, p_texel_buffer_view: ptr::null() },
            VkWriteDescriptorSet { s_type: 35, p_next: ptr::null(), dst_set: dset, dst_binding: 2, dst_array_element: 0, descriptor_count: 1, descriptor_type: 7, p_image_info: ptr::null(), p_buffer_info: &bi_c, p_texel_buffer_view: ptr::null() },
        ];
        unsafe { (self.vk_update_dsets)(self.device, 3, writes.as_ptr(), 0, ptr::null()) };

        let cp_ci = VkCommandPoolCreateInfo { s_type: 39, p_next: ptr::null(), flags: 0, queue_family_index: self.queue_family };
        let mut cpool: VkCommandPool = 0;
        unsafe { (self.vk_create_cpool)(self.device, &cp_ci, ptr::null(), &mut cpool) };

        let cb_ai = VkCommandBufferAllocateInfo { s_type: 40, p_next: ptr::null(), command_pool: cpool, level: 0, command_buffer_count: 1 };
        let mut cbuf: VkCommandBuffer = ptr::null_mut();
        unsafe { (self.vk_alloc_cbufs)(self.device, &cb_ai, &mut cbuf) };

        #[repr(C)]
        struct GemmPush { m: u32, n: u32, k4: u32 }
        let push = GemmPush { m: m as u32, n: n as u32, k4: (k / 4) as u32 };
        let gx = ((n + 15) / 16) as u32;
        let gy = ((m + 15) / 16) as u32;
        let cbi = VkCommandBufferBeginInfo { s_type: 42, p_next: ptr::null(), flags: 1, p_inheritance_info: ptr::null() };
        unsafe {
            (self.vk_begin_cbuf)(cbuf, &cbi);
            (self.vk_cmd_bind_pipe)(cbuf, 1, pipeline);
            (self.vk_cmd_bind_dsets)(cbuf, 1, pipe_layout, 0, 1, &dset, 0, ptr::null());
            (self.vk_cmd_push)(cbuf, pipe_layout, 0x20, 0, 12, &push as *const _ as *const c_void);
            (self.vk_cmd_dispatch)(cbuf, gx, gy, 1);
            (self.vk_end_cbuf)(cbuf);
        }

        let fci = VkFenceCreateInfo { s_type: 8, p_next: ptr::null(), flags: 0 };
        let mut fence: VkFence = 0;
        unsafe { (self.vk_create_fence)(self.device, &fci, ptr::null(), &mut fence) };
        let si = VkSubmitInfo { s_type: 4, p_next: ptr::null(), wait_semaphore_count: 0, p_wait_semaphores: ptr::null(), p_wait_dst_stage_mask: ptr::null(), command_buffer_count: 1, p_command_buffers: &cbuf, signal_semaphore_count: 0, p_signal_semaphores: ptr::null() };
        let rsub = unsafe { (self.vk_queue_submit)(self.queue, 1, &si, fence) };
        if rsub != VK_SUCCESS {
            return Err(format!("vkQueueSubmit(GemmI8) failed: {rsub}"));
        }
        unsafe { (self.vk_wait_fences)(self.device, 1, &fence, 1, u64::MAX) };

        let mut out = vec![0i32; m * n];
        unsafe {
            let mut mp: *mut c_void = ptr::null_mut();
            (self.vk_map_mem)(self.device, mem_c, 0, c_bytes as u64, 0, &mut mp);
            ptr::copy_nonoverlapping(mp as *const u8, out.as_mut_ptr() as *mut u8, c_bytes);
            (self.vk_unmap_mem)(self.device, mem_c);

            (self.vk_destroy_fence)(self.device, fence, ptr::null());
            (self.vk_destroy_cpool)(self.device, cpool, ptr::null());
            (self.vk_destroy_dpool)(self.device, dpool, ptr::null());
            (self.vk_destroy_pipe)(self.device, pipeline, ptr::null());
            (self.vk_destroy_pl)(self.device, pipe_layout, ptr::null());
            (self.vk_destroy_dsl)(self.device, dsl, ptr::null());
            (self.vk_destroy_shader)(self.device, shader, ptr::null());
            (self.vk_destroy_buffer)(self.device, buf_w, ptr::null());
            (self.vk_free_mem)(self.device, mem_w, ptr::null());
            (self.vk_destroy_buffer)(self.device, buf_x, ptr::null());
            (self.vk_free_mem)(self.device, mem_x, ptr::null());
            (self.vk_destroy_buffer)(self.device, buf_c, ptr::null());
            (self.vk_free_mem)(self.device, mem_c, ptr::null());
        }
        Ok(out)
    }
}

impl Drop for VulkanComputeRuntime {
    fn drop(&mut self) {
        unsafe {
            if !self.device.is_null() {
                (self.vk_destroy_device)(self.device, ptr::null());
            }
            if !self.instance.is_null() {
                (self.vk_destroy_instance)(self.instance, ptr::null());
            }
        }
    }
}
