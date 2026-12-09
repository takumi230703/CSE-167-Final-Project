import renderer_common;

float raySegmentDistance(float3 rayOrigin, float3 rayDir, float3 A, float3 B, out float tRay){
    float3 u = rayDir;
    float3 v = B - A;
    float3 w = rayOrigin - A;

    float a = dot(u,u);
    float b = dot(u,v);
    float c = dot(v,v);
    float d = dot(u,w);
    float e = dot(v,w);

    float denom = a*c - b*b;

    float s = (a*e - b*d) / denom;
    s = clamp(s, 0.0, 1.0);

    float3 q = A + s*v;

    tRay = max(dot(u, q - rayOrigin) / a, 0.0);

    float3 p = rayOrigin + tRay*u;

    return length(p - q);
}