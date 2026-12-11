#include "application.hpp"
#include <imgui.h>
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <fstream>
#include <vector>
#include <cstring>
#include <iostream>

using namespace graphics::internal;

namespace {
    struct V { glm::vec3 p; };
    struct U { glm::mat4 model, view, proj; };
    VkShaderModule vs, fs;
    VkDescriptorSetLayout dsl;
    VkDescriptorPool dp;
    VkDescriptorSet ds;
    VkPipelineLayout pl;
    VkPipeline pipe;
    VkBuffer vb, ib, ub;
    VmaAllocation vba, iba, uba;
    V* vbm; uint32_t* ibm; U* ubm;
    uint32_t ic;
    bool persp = true;
    float rot = 0;

    VkShaderModule load(const char* path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f.is_open()) {
            std::cerr << "missing shader: " << path << "\n";
            return VK_NULL_HANDLE;
        }

        size_t s = size_t(f.tellg());
        std::vector<uint32_t> b(s / 4);
        f.seekg(0); f.read((char*)b.data(), s);
        f.close();

        VkShaderModuleCreateInfo i{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        i.codeSize = s; i.pCode = b.data();
        VkShaderModule m;
        vkCreateShaderModule(context.device, &i, 0, &m);
        return m;
    }

    void makeBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
        VkBuffer& buf, VmaAllocation& alloc, void** mem) {
        VkBufferCreateInfo bi{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo ai{};
        ai.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        ai.usage = VMA_MEMORY_USAGE_AUTO;
        vmaCreateBuffer(context.allocator, &bi, &ai, &buf, &alloc, 0);
        vmaMapMemory(context.allocator, alloc, mem);
    }
}

namespace application {

    bool initialize() {
        vs = load("shaders/vertex.vert.spv");
        fs = load("shaders/fragment.frag.spv");

        VkDescriptorSetLayoutBinding b{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT };
        VkDescriptorSetLayoutCreateInfo dl{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        dl.bindingCount = 1; dl.pBindings = &b;
        vkCreateDescriptorSetLayout(context.device, &dl, 0, &dsl);

        VkPipelineLayoutCreateInfo pli{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
        vkCreatePipelineLayout(context.device, &pli, 0, &pl);

        VkDescriptorPoolSize ps{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 };
        VkDescriptorPoolCreateInfo dpi{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        vkCreateDescriptorPool(context.device, &dpi, 0, &dp);
        VkDescriptorSetAllocateInfo dsa{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        dsa.descriptorPool = dp; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &dsl;
        vkAllocateDescriptorSets(context.device, &dsa, &ds);

        makeBuffer(sizeof(U), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, ub, uba, (void**)&ubm);
        VkDescriptorBufferInfo bi{ ub, 0, sizeof(U) };
        VkWriteDescriptorSet w{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        w.dstSet = ds; w.dstBinding = 0; w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(context.device, 1, &w, 0, 0);

        const int N = 24;
        const float R = 1, H = 2, PI = 3.14159265f;

        std::vector<V> verts;
        std::vector<uint32_t> idx;

        for (int i = 0; i <= N; i++) {
            float a = 2 * PI * i / N;
            verts.push_back({ glm::vec3(R * cosf(a),  H * 0.5f, R * sinf(a)) });
        }
        for (int i = 0; i <= N; i++) {
            float a = 2 * PI * i / N;
            verts.push_back({ glm::vec3(R * cosf(a), -H * 0.5f, R * sinf(a)) });
        }
        uint32_t top_c = uint32_t(verts.size());
        verts.push_back({ glm::vec3(0,  H * 0.5f, 0) });
        uint32_t bot_c = uint32_t(verts.size());
        verts.push_back({ glm::vec3(0, -H * 0.5f, 0) });

        for (int i = 0; i < N; i++) {
            uint32_t t1 = i, t2 = i + 1;
            uint32_t b1 = N + 1 + i, b2 = N + 2 + i;
            idx.push_back(t1); idx.push_back(b1); idx.push_back(t2);
            idx.push_back(t2); idx.push_back(b1); idx.push_back(b2);
        }
        for (int i = 0; i < N; i++) {
            idx.push_back(top_c); idx.push_back(i); idx.push_back(i + 1);
        }
        for (int i = 0; i < N; i++) {
            idx.push_back(bot_c); idx.push_back(N + 1 + i + 1); idx.push_back(N + 1 + i);
        }
        ic = uint32_t(idx.size());

        makeBuffer(verts.size() * sizeof(V), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb, vba, (void**)&vbm);
        memcpy(vbm, verts.data(), verts.size() * sizeof(V));
        makeBuffer(idx.size() * 4, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ib, iba, (void**)&ibm);
        memcpy(ibm, idx.data(), idx.size() * 4);

        VkPipelineShaderStageCreateInfo st[2] = {};
        st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT; st[0].module = vs; st[0].pName = "main";
        st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; st[1].module = fs; st[1].pName = "main";

        VkVertexInputBindingDescription vib{ 0, sizeof(V), VK_VERTEX_INPUT_RATE_VERTEX };
        VkVertexInputAttributeDescription via{ 0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0 };
        VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
        vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &vib;
        vi.vertexAttributeDescriptionCount = 1; vi.pVertexAttributeDescriptions = &via;

        VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dsc{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
        dsc.dynamicStateCount = 2; dsc.pDynamicStates = dyn;

        VkPipelineViewportStateCreateInfo vps{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
        vps.viewportCount = 1; vps.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
        rs.lineWidth = 1;

        VkPipelineMultisampleStateCreateInfo ms{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo dss{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
        dss.depthTestEnable = VK_TRUE; dss.depthWriteEnable = VK_TRUE;
        dss.depthCompareOp = VK_COMPARE_OP_LESS;

        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
        cb.attachmentCount = 1; cb.pAttachments = &cba;

        VkGraphicsPipelineCreateInfo pi{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
        pi.stageCount = 2; pi.pStages = st;
        pi.pVertexInputState = &vi; pi.pInputAssemblyState = &ia;
        pi.pViewportState = &vps; pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms; pi.pDepthStencilState = &dss;
        pi.pColorBlendState = &cb; pi.pDynamicState = &dsc;
        pi.layout = pl; pi.renderPass = context.render_pass; pi.subpass = 0;
        vkCreateGraphicsPipelines(context.device, 0, 1, &pi, 0, &pipe);

        return true;
    }

    void shutdown() {
        vkQueueWaitIdle(context.graphics_queue);
        vkDestroyPipeline(context.device, pipe, 0);
        vkDestroyPipelineLayout(context.device, pl, 0);
        vkDestroyDescriptorPool(context.device, dp, 0);
        vkDestroyDescriptorSetLayout(context.device, dsl, 0);
        vmaDestroyBuffer(context.allocator, vb, vba);
        vmaDestroyBuffer(context.allocator, ib, iba);
        vmaDestroyBuffer(context.allocator, ub, uba);
        vkDestroyShaderModule(context.device, vs, 0);
        vkDestroyShaderModule(context.device, fs, 0);
    }

    void update(double time) {
        ImGui::Begin("Cylinder");
        ImGui::Checkbox("Perspective", &persp);
        ImGui::SliderFloat("Rotation", &rot, 0, 360);
        ImGui::End();

        U u;
        u.model = glm::rotate(glm::mat4(1), glm::radians(rot), glm::vec3(0, 1, 0));
        u.model = glm::rotate(u.model, glm::radians(rot), glm::vec3(1, 0, 0));
        u.view = glm::lookAt(glm::vec3(0, 2, 5), glm::vec3(0), glm::vec3(0, 1, 0));
        float a = float(context.swapchain_extent.width) / float(context.swapchain_extent.height);
        u.proj = persp ? glm::perspective(glm::radians(45.0f), a, 0.1f, 100.0f)
            : glm::ortho(-2.0f, 2.0f, -2.0f, 2.0f, 0.1f, 100.0f);
        u.proj[1][1] *= -1.0f;

        memcpy(ubm, &u, sizeof(u));
    }

    void render(const FrameData& fd) {
        vkResetCommandBuffer(fd.command_buffer, 0);
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(fd.command_buffer, &bi);

        VkClearValue cv[2];
        cv[0].color = { {0.1f, 0.1f, 0.15f, 1} };
        cv[1].depthStencil = { 1, 0 };
        VkRenderPassBeginInfo rp{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
        rp.renderPass = context.render_pass; rp.framebuffer = fd.framebuffer;
        rp.renderArea.extent = context.swapchain_extent;
        rp.clearValueCount = 2; rp.pClearValues = cv;
        vkCmdBeginRenderPass(fd.command_buffer, &rp, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport vp{ 0, 0,
                      float(context.swapchain_extent.width),
                      float(context.swapchain_extent.height), 0, 1 };
        vkCmdSetViewport(fd.command_buffer, 0, 1, &vp);
        VkRect2D sc{ {0,0}, context.swapchain_extent };
        vkCmdSetScissor(fd.command_buffer, 0, 1, &sc);

        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            pl, 0, 1, &ds, 0, 0);

        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vb, &off);
        vkCmdBindIndexBuffer(fd.command_buffer, ib, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(fd.command_buffer, ic, 1, 0, 0, 0);

        vkCmdEndRenderPass(fd.command_buffer);
        vkEndCommandBuffer(fd.command_buffer);
    }

} // namespace application
