#include "application.hpp"

#include <imgui.h>

#define GLM_FORCE_DEPTH_ZERO_TO_ONE

#include <glm/glm.hpp>

#include <glm/gtc/matrix_transform.hpp>

#include <glm/gtc/type_ptr.hpp>

#include <fstream>

#include <vector>

#include <cstring>

#include <iostream>


using namespace graphics::internal;


namespace {

    struct V { glm::vec3 p; glm::vec3 n; };


    struct SceneUniforms {

        glm::mat4 view_proj;

        glm::vec4 camera_pos;

        glm::vec4 light_dir;

        glm::vec4 light_color;

        glm::vec4 ambient;

    };

    struct ModelUniform {

        glm::mat4 model;

        glm::vec4 albedo;

        glm::vec4 specular;

    };


    VkShaderModule vs, fs;

    VkDescriptorSetLayout dsl_scene, dsl_model;

    VkDescriptorPool dp;

    VkDescriptorSet ds_scene, ds_model;

    VkPipelineLayout pl;

    VkPipeline pipe;


    VkBuffer vb, ib, ub_scene, ub_model;

    VmaAllocation vba, iba, uba_scene, uba_model;

    V* vbm; uint32_t* ibm;

    SceneUniforms* ubm_scene;

    ModelUniform* ubm_model;

    uint32_t ic;

    float rot = 0.0f;



    // Камера

    float cam_radius = 5.0f;

    float cam_yaw = 0.0f;

    float cam_pitch = 0.5f;

    float cam_fov = 45.0f;


    // Свет

    glm::vec3 light_dir = glm::vec3(0.5f, -1.0f, 0.5f);

    glm::vec3 light_color = glm::vec3(1.0f, 1.0f, 1.0f);

    float light_intensity = 1.0f;

    glm::vec3 ambient_color = glm::vec3(0.1f, 0.1f, 0.1f);


    // Материал

    glm::vec3 albedo = glm::vec3(0.5f, 0.5f, 0.8f);

    glm::vec3 specular = glm::vec3(1.0f);

    float shininess = 32.0f;


    VkShaderModule load(const char* path) {

        std::ifstream f(path, std::ios::binary | std::ios::ate);

        if (!f.is_open()) return VK_NULL_HANDLE;

        size_t s = size_t(f.tellg());

        std::vector<uint32_t> b(s / 4);

        f.seekg(0); f.read((char*)b.data(), s); f.close();

        VkShaderModuleCreateInfo i{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };

        i.codeSize = s; i.pCode = b.data();

        VkShaderModule m;

        vkCreateShaderModule(context.device, &i, 0, &m);

        return m;

    }


    void makeBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buf, VmaAllocation& alloc, void** mem) {

        VkBufferCreateInfo bi{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };

        bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo ai{};

        ai.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;

        ai.usage = VMA_MEMORY_USAGE_AUTO;

        vmaCreateBuffer(context.allocator, &bi, &ai, &buf, &alloc, 0);

        vmaMapMemory(context.allocator, alloc, mem);

    }


    void generateCylinder(std::vector<V>& verts, std::vector<uint32_t>& idx, float R, float H, int N) {

        float half = H * 0.5f;

        float PI = 3.14159265f;


        // Боковая поверхность

        for (int i = 0; i <= N; i++) {

            float a = 2 * PI * i / N;

            float x = R * cosf(a), z = R * sinf(a);

            verts.push_back({ glm::vec3(x, half, z), glm::vec3(x / R, 0.0f, z / R) });

        }

        // Боковая поверхность

        for (int i = 0; i <= N; i++) {

            float a = 2 * PI * i / N;

            float x = R * cosf(a), z = R * sinf(a);

            verts.push_back({ glm::vec3(x, -half, z), glm::vec3(x / R, 0.0f, z / R) });

        }

        // Центры крышек

        uint32_t top_c = verts.size();

        verts.push_back({ glm::vec3(0, half, 0), glm::vec3(0, 1, 0) });

        uint32_t bot_c = verts.size();

        verts.push_back({ glm::vec3(0, -half, 0), glm::vec3(0, -1, 0) });


        // Вершины крышек

        uint32_t top_start = verts.size();

        for (int i = 0; i <= N; i++) {

            float a = 2 * PI * i / N;

            verts.push_back({ glm::vec3(R * cosf(a), half, R * sinf(a)), glm::vec3(0, 1, 0) });

        }

        uint32_t bot_start = verts.size();

        for (int i = 0; i <= N; i++) {

            float a = 2 * PI * i / N;

            verts.push_back({ glm::vec3(R * cosf(a), -half, R * sinf(a)), glm::vec3(0, -1, 0) });

        }


        // Индексы боковой поверхности

        for (int i = 0; i < N; i++) {

            idx.push_back(i); idx.push_back(N + 1 + i); idx.push_back(i + 1);

            idx.push_back(i + 1); idx.push_back(N + 1 + i); idx.push_back(N + 2 + i);

        }

        // Индексы верхней крышки

        for (int i = 0; i < N; i++) {

            idx.push_back(top_c); idx.push_back(top_start + i); idx.push_back(top_start + i + 1);

        }

        for (int i = 0; i < N; i++) {

            idx.push_back(bot_c); idx.push_back(bot_start + i + 1); idx.push_back(bot_start + i);

        }

    }

}


namespace application {


    bool initialize() {

        vs = load("shaders/vertex.vert.spv");

        fs = load("shaders/fragment.frag.spv");
        VkDescriptorSetLayoutBinding b_scene{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT };

        VkDescriptorSetLayoutCreateInfo dl_scene{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };

        dl_scene.bindingCount = 1; dl_scene.pBindings = &b_scene;

        vkCreateDescriptorSetLayout(context.device, &dl_scene, 0, &dsl_scene);

        VkDescriptorSetLayoutBinding b_model{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT };

        VkDescriptorSetLayoutCreateInfo dl_model{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };

        dl_model.bindingCount = 1; dl_model.pBindings = &b_model;

        vkCreateDescriptorSetLayout(context.device, &dl_model, 0, &dsl_model);


        VkDescriptorSetLayout layouts[] = { dsl_scene, dsl_model };

        VkPipelineLayoutCreateInfo pli{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };

        pli.setLayoutCount = 2; pli.pSetLayouts = layouts;

        vkCreatePipelineLayout(context.device, &pli, 0, &pl);

        VkDescriptorPoolSize ps{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2 };

        VkDescriptorPoolCreateInfo dpi{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };

        dpi.maxSets = 2; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;

        vkCreateDescriptorPool(context.device, &dpi, 0, &dp);

        VkDescriptorSetAllocateInfo dsa{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };

        dsa.descriptorPool = dp;

        dsa.descriptorSetCount = 1; dsa.pSetLayouts = &dsl_scene;

        vkAllocateDescriptorSets(context.device, &dsa, &ds_scene);



        dsa.pSetLayouts = &dsl_model;

        vkAllocateDescriptorSets(context.device, &dsa, &ds_model);

        makeBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, ub_scene, uba_scene, (void**)&ubm_scene);

        makeBuffer(sizeof(ModelUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, ub_model, uba_model, (void**)&ubm_model);


        VkDescriptorBufferInfo bi_scene{ ub_scene, 0, sizeof(SceneUniforms) };

        VkDescriptorBufferInfo bi_model{ ub_model, 0, sizeof(ModelUniform) };


        VkWriteDescriptorSet w[2] = {};

        w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;

        w[0].dstSet = ds_scene; w[0].dstBinding = 0; w[0].descriptorCount = 1;

        w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[0].pBufferInfo = &bi_scene;



        w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;

        w[1].dstSet = ds_model; w[1].dstBinding = 0; w[1].descriptorCount = 1;

        w[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[1].pBufferInfo = &bi_model;



        vkUpdateDescriptorSets(context.device, 2, w, 0, 0);

        std::vector<V> verts;

        std::vector<uint32_t> idx;

        generateCylinder(verts, idx, 1.0f, 2.0f, 50);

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

        VkVertexInputAttributeDescription via[2];

        via[0] = { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(V, p) };

        via[1] = { 1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(V, n) };


        VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };

        vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &vib;

        vi.vertexAttributeDescriptionCount = 2; vi.pVertexAttributeDescriptions = via;


        VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };

        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;


        VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };

        VkPipelineDynamicStateCreateInfo dsc{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };

        dsc.dynamicStateCount = 2; dsc.pDynamicStates = dyn;


        VkPipelineViewportStateCreateInfo vps{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };

        vps.viewportCount = 1; vps.scissorCount = 1;


        VkPipelineRasterizationStateCreateInfo rs{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };

        rs.polygonMode = VK_POLYGON_MODE_FILL;

        rs.cullMode = VK_CULL_MODE_BACK_BIT;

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

        vkDestroyDescriptorSetLayout(context.device, dsl_scene, 0);

        vkDestroyDescriptorSetLayout(context.device, dsl_model, 0);

        vmaDestroyBuffer(context.allocator, vb, vba);

        vmaDestroyBuffer(context.allocator, ib, iba);

        vmaDestroyBuffer(context.allocator, ub_scene, uba_scene);

        vmaDestroyBuffer(context.allocator, ub_model, uba_model);

        vkDestroyShaderModule(context.device, vs, 0);

        vkDestroyShaderModule(context.device, fs, 0);

    }


    void update(double time) {

        ImGui::Begin("Settings");

        ImGui::SliderFloat("Rotation", &rot, 0.0f, 360.0f);


        ImGui::SeparatorText("Camera");

        ImGui::SliderFloat("Cam Radius", &cam_radius, 1.0f, 20.0f);

        ImGui::SliderFloat("Cam Yaw", &cam_yaw, 0.0f, 6.28f);

        ImGui::SliderFloat("Cam Pitch", &cam_pitch, -1.5f, 1.5f);

        ImGui::SliderFloat("Cam FOV", &cam_fov, 10.0f, 120.0f);


        ImGui::SeparatorText("Directional Light");

        ImGui::SliderFloat3("Light Dir", glm::value_ptr(light_dir), -1.0f, 1.0f);

        ImGui::ColorEdit3("Light Color", glm::value_ptr(light_color));

        ImGui::SliderFloat("Light Intensity", &light_intensity, 0.0f, 5.0f);

        ImGui::ColorEdit3("Ambient", glm::value_ptr(ambient_color));


        ImGui::SeparatorText("Material");

        ImGui::ColorEdit3("Albedo", glm::value_ptr(albedo));

        ImGui::ColorEdit3("Specular", glm::value_ptr(specular));

        ImGui::SliderFloat("Shininess", &shininess, 1.0f, 256.0f);

        ImGui::End();

        SceneUniforms su;

        float cam_x = cam_radius * cosf(cam_pitch) * sinf(cam_yaw);

        float cam_y = cam_radius * sinf(cam_pitch);

        float cam_z = cam_radius * cosf(cam_pitch) * cosf(cam_yaw);

        glm::vec3 camera_pos(cam_x, cam_y, cam_z);


        glm::mat4 view = glm::lookAt(camera_pos, glm::vec3(0, 0, 0), glm::vec3(0, 1, 0));

        float aspect = float(context.swapchain_extent.width) / float(context.swapchain_extent.height);

        glm::mat4 proj = glm::perspective(glm::radians(cam_fov), aspect, 0.1f, 100.0f);

        proj[1][1] *= -1.0f;


        su.view_proj = proj * view;

        su.camera_pos = glm::vec4(camera_pos, 1.0f);

        su.light_dir = glm::vec4(glm::normalize(light_dir), 0.0f);

        su.light_color = glm::vec4(light_color * light_intensity, 1.0f);

        su.ambient = glm::vec4(ambient_color, 1.0f);

        memcpy(ubm_scene, &su, sizeof(SceneUniforms));

        ModelUniform mu;

        mu.model = glm::rotate(glm::mat4(1.0f), glm::radians(rot), glm::vec3(0, 1, 0));

        mu.albedo = glm::vec4(albedo, 1.0f);

        mu.specular = glm::vec4(specular, shininess);

        memcpy(ubm_model, &mu, sizeof(ModelUniform));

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


        VkViewport vp{ 0, 0, float(context.swapchain_extent.width), float(context.swapchain_extent.height), 0, 1 };

        vkCmdSetViewport(fd.command_buffer, 0, 1, &vp);

        VkRect2D sc{ {0,0}, context.swapchain_extent };

        vkCmdSetScissor(fd.command_buffer, 0, 1, &sc);


        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);

        VkDescriptorSet sets[] = { ds_scene, ds_model };

        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 2, sets, 0, 0);


        VkDeviceSize off = 0;

        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vb, &off);

        vkCmdBindIndexBuffer(fd.command_buffer, ib, 0, VK_INDEX_TYPE_UINT32);

        vkCmdDrawIndexed(fd.command_buffer, ic, 1, 0, 0, 0);


        vkCmdEndRenderPass(fd.command_buffer);

        vkEndCommandBuffer(fd.command_buffer);

    }

}
