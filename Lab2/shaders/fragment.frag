#version 450
layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec3 inPos;
layout(location = 0) out vec4 outColor;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    vec4 camera_position;
    vec4 light_direction;
    vec4 light_color;
    vec4 ambient_light;
} scene;


layout(std140, set = 1, binding = 0) uniform ModelUniforms {

    mat4 model;

    vec4 albedo;

    vec4 specular;

} model_data;


void main() {
    vec3 N = normalize(inNormal);
    vec3 L = normalize(-scene.light_direction.xyz);
    vec3 V = normalize(scene.camera_position.xyz - inPos);
    vec3 H = normalize(L + V);

    vec3 ambient = scene.ambient_light.xyz * model_data.albedo.xyz;

    float diff = max(dot(N, L), 0.0);
    vec3 diffuse = diff * model_data.albedo.xyz * scene.light_color.xyz;

    float spec = pow(max(dot(N, H), 0.0), model_data.specular.w);
    vec3 specular = spec * model_data.specular.xyz * scene.light_color.xyz;

    vec3 finalColor = ambient + diffuse + specular;

    outColor = vec4(finalColor, 1.0);
}