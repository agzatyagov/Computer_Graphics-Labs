#version 450

layout(location = 0) in vec3 inPos;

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
    gl_Position = scene.shadow_projection * model_data.model * vec4(inPos, 1.0);
}