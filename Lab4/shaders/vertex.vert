#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(location = 0) out vec3 outNormal;
layout(location = 1) out vec3 outPos;
layout(location = 2) out vec2 outUV;
layout(location = 3) out vec4 outShadowPos;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    mat4 shadow_projection;
    vec4 camera_position;
    vec4 light_direction;
    vec4 light_color;
    vec4 ambient_light;
} scene;

layout(std140, set = 0, binding = 1) uniform ModelUniforms {
    mat4 model;
    vec4 albedo;
    vec4 specular;
} model_data;

void main() {
    vec4 worldPos = model_data.model * vec4(inPos, 1.0);
    gl_Position = scene.view_projection * worldPos;

    mat3 normalMatrix = mat3(transpose(inverse(model_data.model)));
    outNormal = normalMatrix * inNormal;
    outPos = worldPos.xyz;
    outUV = inUV;
    outShadowPos = scene.shadow_projection * worldPos;
}