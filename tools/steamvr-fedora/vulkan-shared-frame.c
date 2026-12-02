#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

static void check(VkResult result, const char *call) {
    if (result != VK_SUCCESS) {
        fprintf(stderr, "%ld: %s: %d\n", (long)getpid(), call, result);
        exit(1);
    }
}
#define VK(call) check((call), #call)

struct Context {
    VkInstance instance;
    VkPhysicalDevice gpu;
    VkDevice device;
    VkQueue queue;
    uint32_t family;
};

static struct Context init(void) {
    struct Context c = {0};
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "nvdriver shared frame probe",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo instance = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
    };
    VK(vkCreateInstance(&instance, NULL, &c.instance));
    uint32_t count = 8;
    VkPhysicalDevice devices[8];
    VK(vkEnumeratePhysicalDevices(c.instance, &count, devices));
    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devices[i], &props);
        if (props.vendorID == 0x10de && props.deviceID == 0x2204)
            c.gpu = devices[i];
    }
    if (!c.gpu) exit(2);
    VkQueueFamilyProperties families[32];
    count = 32;
    vkGetPhysicalDeviceQueueFamilyProperties(c.gpu, &count, families);
    for (c.family = 0; c.family < count; ++c.family)
        if (families[c.family].queueFlags & VK_QUEUE_GRAPHICS_BIT) break;
    if (c.family == count) exit(2);
    float priority = 1.0;
    VkDeviceQueueCreateInfo queue = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = c.family,
        .queueCount = 1, .pQueuePriorities = &priority,
    };
    const char *extensions[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
                                VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES, .timelineSemaphore = VK_TRUE,
    };
    VkDeviceCreateInfo device = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &timeline,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue,
        .enabledExtensionCount = 2, .ppEnabledExtensionNames = extensions,
    };
    VK(vkCreateDevice(c.gpu, &device, NULL, &c.device));
    vkGetDeviceQueue(c.device, c.family, 0, &c.queue);
    return c;
}

static uint32_t memory_type(struct Context c, uint32_t available, VkMemoryPropertyFlags wanted) {
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(c.gpu, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
        if ((available & (1u << i)) && (props.memoryTypes[i].propertyFlags & wanted) == wanted)
            return i;
    exit(2);
}

static void image_barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout old_layout,
                          VkImageLayout new_layout, uint32_t src, uint32_t dst,
                          VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                          VkAccessFlags src_access, VkAccessFlags dst_access) {
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = src_access, .dstAccessMask = dst_access,
        .oldLayout = old_layout, .newLayout = new_layout,
        .srcQueueFamilyIndex = src, .dstQueueFamilyIndex = dst,
        .image = image, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, NULL, 0, NULL, 1, &barrier);
}

int main(int argc, char **argv) {
    const int consumer = argc == 3;
    const VkExtent3D extent = {2508, 2256, 1};
    struct Context c = init();
    VkExternalMemoryImageCreateInfo external_image = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkImageCreateInfo image_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = &external_image,
        .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_SRGB, .extent = extent,
        .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
    };
    VkImage image;
    VK(vkCreateImage(c.device, &image_info, NULL, &image));
    VkMemoryRequirements requirements;
    vkGetImageMemoryRequirements(c.device, image, &requirements);
    VkImportMemoryFdInfoKHR import_image = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, .fd = consumer ? atoi(argv[1]) : -1,
    };
    VkExportMemoryAllocateInfo export_image = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkMemoryDedicatedAllocateInfo dedicated = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .image = image,
        .pNext = consumer ? (void *)&import_image : (void *)&export_image,
    };
    VkMemoryAllocateInfo allocation = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &dedicated,
        .allocationSize = requirements.size,
        .memoryTypeIndex = memory_type(c, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    VkDeviceMemory memory;
    VK(vkAllocateMemory(c.device, &allocation, NULL, &memory));
    VK(vkBindImageMemory(c.device, image, memory, 0));

    VkExportSemaphoreCreateInfo export_semaphore = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkSemaphoreTypeCreateInfo sem_type = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .pNext = consumer ? NULL : &export_semaphore,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
    };
    VkSemaphoreCreateInfo sem_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &sem_type,
    };
    VkSemaphore semaphore;
    VK(vkCreateSemaphore(c.device, &sem_info, NULL, &semaphore));
    VkCommandPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = c.family,
    };
    VkCommandPool pool;
    VK(vkCreateCommandPool(c.device, &pool_info, NULL, &pool));
    VkCommandBufferAllocateInfo command_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    VkCommandBuffer cmd;
    VK(vkAllocateCommandBuffers(c.device, &command_info, &cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(cmd, &begin));
    if (consumer) {
        PFN_vkImportSemaphoreFdKHR import_sem =
            (PFN_vkImportSemaphoreFdKHR)vkGetDeviceProcAddr(c.device, "vkImportSemaphoreFdKHR");
        VkImportSemaphoreFdInfoKHR info = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR, .semaphore = semaphore,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT, .fd = atoi(argv[2]),
        };
        VK(import_sem(c.device, &info));
        VkBufferCreateInfo readback_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 4,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        };
        VkBuffer readback;
        VK(vkCreateBuffer(c.device, &readback_info, NULL, &readback));
        vkGetBufferMemoryRequirements(c.device, readback, &requirements);
        VkMemoryAllocateInfo host_info = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = requirements.size,
            .memoryTypeIndex = memory_type(c, requirements.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
        };
        VkDeviceMemory host;
        VK(vkAllocateMemory(c.device, &host_info, NULL, &host));
        VK(vkBindBufferMemory(c.device, readback, host, 0));
        image_barrier(cmd, image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                      VK_QUEUE_FAMILY_EXTERNAL, c.family, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy region = {
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageOffset = {extent.width / 2, extent.height / 2, 0}, .imageExtent = {1, 1, 1},
        };
        vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, readback, 1, &region);
        VK(vkEndCommandBuffer(cmd));
        const uint64_t value = 1;
        VkTimelineSemaphoreSubmitInfo sem = {
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = &value,
        };
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo submit = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &sem,
            .waitSemaphoreCount = 1, .pWaitSemaphores = &semaphore, .pWaitDstStageMask = &stage,
            .commandBufferCount = 1, .pCommandBuffers = &cmd,
        };
        VkFenceCreateInfo fence_info = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence;
        VK(vkCreateFence(c.device, &fence_info, NULL, &fence));
        VK(vkQueueSubmit(c.queue, 1, &submit, fence));
        VK(vkWaitForFences(c.device, 1, &fence, VK_TRUE, 4000000000ULL));
        void *mapping;
        VK(vkMapMemory(c.device, host, 0, 4, 0, &mapping));
        const unsigned char *pixel = mapping;
        printf("Cross-process image and timeline: RGBA %u %u %u %u\n",
               pixel[0], pixel[1], pixel[2], pixel[3]);
        const int passed = pixel[0] == 255 && pixel[1] == 0 && pixel[2] == 255 && pixel[3] == 255;
        vkUnmapMemory(c.device, host);
        vkDestroyFence(c.device, fence, NULL);
        vkDestroyBuffer(c.device, readback, NULL);
        vkFreeMemory(c.device, host, NULL);
        if (!passed) return 4;
    } else {
        image_barrier(cmd, image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                      VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      0, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkClearColorValue color = {.float32 = {1.0f, 0.0f, 1.0f, 1.0f}};
        VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &range);
        image_barrier(cmd, image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                      c.family, VK_QUEUE_FAMILY_EXTERNAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, 0);
        VK(vkEndCommandBuffer(cmd));
        PFN_vkGetMemoryFdKHR export_mem = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(c.device, "vkGetMemoryFdKHR");
        PFN_vkGetSemaphoreFdKHR export_sem = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(c.device, "vkGetSemaphoreFdKHR");
        VkMemoryGetFdInfoKHR mem_fd_info = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, .memory = memory,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
        };
        VkSemaphoreGetFdInfoKHR sem_fd_info = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR, .semaphore = semaphore,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
        };
        int mem_fd, sem_fd;
        VK(export_mem(c.device, &mem_fd_info, &mem_fd));
        VK(export_sem(c.device, &sem_fd_info, &sem_fd));
        if (fcntl(mem_fd, F_SETFD, 0) == -1 || fcntl(sem_fd, F_SETFD, 0) == -1) {
            perror("make Vulkan handles available to the child");
            return 3;
        }
        char mem_arg[20], sem_arg[20];
        snprintf(mem_arg, sizeof mem_arg, "%d", mem_fd);
        snprintf(sem_arg, sizeof sem_arg, "%d", sem_fd);
        pid_t child = fork();
        if (child < 0) return 3;
        if (child == 0) {
            execl("/proc/self/exe", argv[0], mem_arg, sem_arg, (char *)NULL);
            _exit(3);
        }
        close(mem_fd);
        close(sem_fd);
        uint64_t value = 1;
        VkTimelineSemaphoreSubmitInfo sem = {
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &value,
        };
        VkSubmitInfo submit = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &sem,
            .commandBufferCount = 1, .pCommandBuffers = &cmd,
            .signalSemaphoreCount = 1, .pSignalSemaphores = &semaphore,
        };
        VK(vkQueueSubmit(c.queue, 1, &submit, VK_NULL_HANDLE));
        int status;
        pid_t result;
        do { result = waitpid(child, &status, 0); } while (result < 0 && errno == EINTR);
        if (result < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) return 1;
        VK(vkQueueWaitIdle(c.queue));
    }
    vkDestroyCommandPool(c.device, pool, NULL);
    vkDestroySemaphore(c.device, semaphore, NULL);
    vkDestroyImage(c.device, image, NULL);
    vkFreeMemory(c.device, memory, NULL);
    vkDestroyDevice(c.device, NULL);
    vkDestroyInstance(c.instance, NULL);
    return 0;
}
