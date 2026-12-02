#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vk_layer.h>

struct instance {
    struct instance *next;
    void *key;
    VkInstance handle;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_GetPhysicalDeviceProcAddr phys;
};
struct image {
    struct image *next;
    VkImage handle;
};
struct device {
    struct device *next;
    void *key;
    PFN_vkGetDeviceProcAddr gdpa;
    struct image *images;
    int ga102;
};
static struct instance *instances;
static struct device *devices;
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static void *key(const void *dispatchable)
{
    void *result;
    memcpy(&result, dispatchable, sizeof result);
    return result;
}
static struct instance *instance_for(const void *h)
{
    struct instance *p;
    pthread_mutex_lock(&mutex);
    for (p = instances; p && p->key != key(h); p = p->next) {}
    pthread_mutex_unlock(&mutex);
    return p;
}
static struct device *device_for(VkDevice h)
{
    struct device *p;
    pthread_mutex_lock(&mutex);
    for (p = devices; p && p->key != key(h); p = p->next) {}
    pthread_mutex_unlock(&mutex);
    return p;
}
static VkResult VKAPI_CALL create_instance(const VkInstanceCreateInfo *info,
        const VkAllocationCallbacks *alloc, VkInstance *out)
{
    VkLayerInstanceCreateInfo *chain = (void *)info->pNext;
    while (chain && (chain->sType != VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO ||
           chain->function != VK_LAYER_LINK_INFO)) chain = (void *)chain->pNext;
    if (!chain) return VK_ERROR_INITIALIZATION_FAILED;
    struct instance *state = calloc(1, sizeof *state);
    if (!state) return VK_ERROR_OUT_OF_HOST_MEMORY;
    state->gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    state->phys = chain->u.pLayerInfo->pfnNextGetPhysicalDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
    PFN_vkCreateInstance call = (PFN_vkCreateInstance)state->gipa(NULL, "vkCreateInstance");
    VkResult result = call(info, alloc, out);
    if (result != VK_SUCCESS) { free(state); return result; }
    state->handle = *out;
    state->key = key(*out);
    pthread_mutex_lock(&mutex);
    state->next = instances;
    instances = state;
    pthread_mutex_unlock(&mutex);
    return result;
}
static void VKAPI_CALL destroy_instance(VkInstance h, const VkAllocationCallbacks *alloc)
{
    struct instance *state = instance_for(h);
    PFN_vkDestroyInstance call = (PFN_vkDestroyInstance)state->gipa(h, "vkDestroyInstance");
    pthread_mutex_lock(&mutex);
    struct instance **p = &instances;
    while (*p != state) p = &(*p)->next;
    *p = state->next;
    pthread_mutex_unlock(&mutex);
    call(h, alloc);
    free(state);
}
static VkResult VKAPI_CALL create_device(VkPhysicalDevice phys, const VkDeviceCreateInfo *info,
        const VkAllocationCallbacks *alloc, VkDevice *out)
{
    VkLayerDeviceCreateInfo *chain = (void *)info->pNext;
    while (chain && (chain->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO ||
           chain->function != VK_LAYER_LINK_INFO)) chain = (void *)chain->pNext;
    struct instance *inst = instance_for(phys);
    if (!chain || !inst) return VK_ERROR_INITIALIZATION_FAILED;
    struct device *state = calloc(1, sizeof *state);
    if (!state) return VK_ERROR_OUT_OF_HOST_MEMORY;
    PFN_vkGetInstanceProcAddr next = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    state->gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
    PFN_vkCreateDevice call = (PFN_vkCreateDevice)next(inst->handle, "vkCreateDevice");
    VkResult result = call(phys, info, alloc, out);
    if (result != VK_SUCCESS) { free(state); return result; }
    PFN_vkGetPhysicalDeviceProperties get_properties = (PFN_vkGetPhysicalDeviceProperties)
        next(inst->handle, "vkGetPhysicalDeviceProperties");
    VkPhysicalDeviceProperties properties;
    get_properties(phys, &properties);
    state->ga102 = properties.vendorID == 0x10de && properties.deviceID == 0x2204;
    state->key = key(*out);
    pthread_mutex_lock(&mutex);
    state->next = devices;
    devices = state;
    pthread_mutex_unlock(&mutex);
    return result;
}
static void VKAPI_CALL destroy_device(VkDevice h, const VkAllocationCallbacks *alloc)
{
    struct device *state = device_for(h);
    PFN_vkDestroyDevice call = (PFN_vkDestroyDevice)state->gdpa(h, "vkDestroyDevice");
    pthread_mutex_lock(&mutex);
    struct device **p = &devices;
    while (*p != state) p = &(*p)->next;
    *p = state->next;
    pthread_mutex_unlock(&mutex);
    while (state->images) {
        struct image *img = state->images;
        state->images = img->next;
        free(img);
    }
    call(h, alloc);
    free(state);
}
static VkResult VKAPI_CALL create_image(VkDevice h, const VkImageCreateInfo *info,
        const VkAllocationCallbacks *alloc, VkImage *out)
{
    struct device *state = device_for(h);
    PFN_vkCreateImage call = (PFN_vkCreateImage)state->gdpa(h, "vkCreateImage");
    VkResult result = call(h, info, alloc, out);
    if (result != VK_SUCCESS || !state->ga102 || info->format != VK_FORMAT_D24_UNORM_S8_UINT ||
        info->pNext || info->flags || info->tiling != VK_IMAGE_TILING_OPTIMAL)
        return result;
    struct image *img = calloc(1, sizeof *img);
    if (!img) return result;
    img->handle = *out;
    pthread_mutex_lock(&mutex);
    img->next = state->images;
    state->images = img;
    pthread_mutex_unlock(&mutex);
    return result;
}
static void VKAPI_CALL destroy_image(VkDevice h, VkImage image, const VkAllocationCallbacks *alloc)
{
    struct device *state = device_for(h);
    PFN_vkDestroyImage call = (PFN_vkDestroyImage)state->gdpa(h, "vkDestroyImage");
    pthread_mutex_lock(&mutex);
    struct image **p = &state->images;
    while (*p && (*p)->handle != image) p = &(*p)->next;
    if (*p) {
        struct image *img = *p;
        *p = img->next;
        free(img);
    }
    pthread_mutex_unlock(&mutex);
    call(h, image, alloc);
}
static VkResult VKAPI_CALL allocate_memory(VkDevice h, const VkMemoryAllocateInfo *info,
        const VkAllocationCallbacks *alloc, VkDeviceMemory *out)
{
    struct device *state = device_for(h);
    PFN_vkAllocateMemory call = (PFN_vkAllocateMemory)state->gdpa(h, "vkAllocateMemory");
    const VkMemoryDedicatedAllocateInfo *d = info->pNext;
    if (!d || d->sType != VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO ||
        d->pNext || !d->image || d->buffer) return call(h, info, alloc, out);
    pthread_mutex_lock(&mutex);
    struct image *img;
    for (img = state->images; img && img->handle != d->image; img = img->next) {}
    const int match = img != NULL;
    pthread_mutex_unlock(&mutex);
    if (!match) return call(h, info, alloc, out);
    PFN_vkGetImageMemoryRequirements2 req = (PFN_vkGetImageMemoryRequirements2)
        state->gdpa(h, "vkGetImageMemoryRequirements2");
    if (!req) req = (PFN_vkGetImageMemoryRequirements2)
        state->gdpa(h, "vkGetImageMemoryRequirements2KHR");
    if (!req) return call(h, info, alloc, out);
    VkMemoryDedicatedRequirements dedicated = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
    };
    VkMemoryRequirements2 requirements = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &dedicated,
    };
    VkImageMemoryRequirementsInfo2 image = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, .image = d->image,
    };
    req(h, &image, &requirements);
    if (dedicated.requiresDedicatedAllocation) return call(h, info, alloc, out);
    VkMemoryAllocateInfo ordinary = *info;
    ordinary.pNext = NULL;
    fprintf(stderr, "nvdriver depth probe: using non-dedicated D24S8 allocation (%llu bytes)\n",
            (unsigned long long)ordinary.allocationSize);
    return call(h, &ordinary, alloc, out);
}
static PFN_vkVoidFunction VKAPI_CALL gdpa(VkDevice h, const char *name);
static PFN_vkVoidFunction VKAPI_CALL gipa(VkInstance h, const char *name);
#define ENTRY(n, f) if (!strcmp(name, #n)) return (PFN_vkVoidFunction)f;
static PFN_vkVoidFunction device_entry(const char *name)
{
    ENTRY(vkGetDeviceProcAddr, gdpa)
    ENTRY(vkDestroyDevice, destroy_device)
    ENTRY(vkCreateImage, create_image)
    ENTRY(vkDestroyImage, destroy_image)
    ENTRY(vkAllocateMemory, allocate_memory)
    return NULL;
}
static PFN_vkVoidFunction VKAPI_CALL gdpa(VkDevice h, const char *name)
{
    PFN_vkVoidFunction f = device_entry(name);
    return f ? f : device_for(h)->gdpa(h, name);
}
static PFN_vkVoidFunction VKAPI_CALL gipa(VkInstance h, const char *name)
{
    ENTRY(vkGetInstanceProcAddr, gipa)
    ENTRY(vkCreateInstance, create_instance)
    if (!h) return NULL;
    ENTRY(vkDestroyInstance, destroy_instance)
    ENTRY(vkCreateDevice, create_device)
    PFN_vkVoidFunction f = device_entry(name);
    return f ? f : instance_for(h)->gipa(h, name);
}
static PFN_vkVoidFunction VKAPI_CALL phys_gpa(VkInstance h, const char *name)
{
    struct instance *state = instance_for(h);
    return state && state->phys ? state->phys(h, name) : NULL;
}
VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *v)
{
    if (!v || v->loaderLayerInterfaceVersion < 2) return VK_ERROR_INITIALIZATION_FAILED;
    v->loaderLayerInterfaceVersion = 2;
    v->pfnGetInstanceProcAddr = gipa;
    v->pfnGetDeviceProcAddr = gdpa;
    v->pfnGetPhysicalDeviceProcAddr = phys_gpa;
    return VK_SUCCESS;
}
