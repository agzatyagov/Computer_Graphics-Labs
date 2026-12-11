#version 450

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec3 inPos;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inShadowPos;

layout(location = 0) out vec4 outColor;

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

layout(set = 0, binding = 2) uniform sampler2D texSampler;
layout(set = 0, binding = 3) uniform sampler2DShadow shadowSampler;

void main() {
    vec3 albedo = texture(texSampler, inUV).rgb;

    vec3 projCoords = inShadowPos.xyz / inShadowPos.w;
    projCoords.xy = projCoords.xy * 0.5 + 0.5; //перевод в текстурные

    float shadow = 1.0;
    if (projCoords.z <= 1.0) {
    shadow = texture(shadowSampler, projCoords);
 }

    vec3 N = normalize(inNormal);
    vec3 L = normalize(-scene.light_direction.xyz);
    vec3 V = normalize(scene.camera_position.xyz - inPos);
    vec3 H = normalize(L + V);

    vec3 ambient = scene.ambient_light.xyz * albedo;
    float diff = max(dot(N, L), 0.0);
    vec3 diffuse = diff * albedo * scene.light_color.xyz;

    float spec = pow(max(dot(N, H), 0.0), model_data.specular.w);
    vec3 specular = spec * model_data.specular.xyz * scene.light_color.xyz;

    vec3 finalColor = ambient + (diffuse + specular) * shadow;
    outColor = vec4(finalColor, 1.0);
}