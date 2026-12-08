#version 300 es
layout(location=0) in vec4 position;
layout(location=1) in vec3 normal;
uniform mat4 mv;
uniform mat4 p;
out vec3 vnormal;
out vec3 vpos;
void main()
{
    vec4 vp = mv * position;
    gl_Position = p * vp;
    vnormal = mat3(mv) * normal;
    vpos = vp.xyz;
}
