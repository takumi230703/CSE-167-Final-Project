import renderer_common;
import lightning;
float ellipsoidDensity(float3 p, float3 center, float3 radii) {
    float3 q = (p - center) / radii;
    return smoothstep(0.0, 1.0, 1.0 - dot(q, q));
}

// Build the cloud from three overlapping ellipsoids.
// p is measured relative to the cloud center.
// Take the maximum density so overlap does not add the densities together.

float cloudDensity(float3 p) {
    float left = ellipsoidDensity(
        p, float3(-1.25, -0.10, 0.0), float3(1.05, 0.46, 0.67));
    float middle = ellipsoidDensity(
        p, float3(0.0, 0.12, 0.0), float3(1.30, 0.78, 0.90));
    float right = ellipsoidDensity(
        p, float3(1.20, -0.06, 0.10), float3(1.05, 0.55, 0.75));

    return max(left, max(middle, right));
}
[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid : SV_DispatchThreadID,
                  uniform float3 background,
                  uniform Camera camera,
                  StructuredBuffer<Shape> shapes,
                  uniform int num_shapes,
                  uniform float time,
                  StructuredBuffer<Sphere> spheres,
                  StructuredBuffer<TriangleMesh> meshes,
                  StructuredBuffer<float3> vertices,
                  StructuredBuffer<float3> vertex_normals,
                  StructuredBuffer<uint3> triangles,
                  StructuredBuffer<BVHNode> bvh_nodes,
                  StructuredBuffer<PointLight> lights,
                  uniform int num_lights,
                  uniform int max_depth,
                  StructuredBuffer<float3> bolt_points,
                  uniform int num_bolt_segments,
                  uniform float progress,
                  RWTexture2D<float4> image) {
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    // Turn this pixel's center into a camera ray.
    float2 pixel = float2(tid) + 0.5;
    float x = 2.0 * pixel.x / float(width) - 1.0;
    float y = 1.0 - 2.0 * pixel.y / float(height);
    float halfWidth = tan(radians(camera.fov_x) * 0.5);
    float halfHeight = halfWidth * float(height) / float(width);
    
    // Create one ray through the center of this pixel.
    // The horizontal field of view sets the ray spread.
    // The image aspect ratio determines the vertical spread.
    float3 cameraRay = float3(x * halfWidth, y * halfHeight, -1.0);
    float3 rayOrigin = xform_pt(camera.cam_to_world, float3(0.0, 0.0, 0.0));
    float3 rayDir = normalize(xform_vec(camera.cam_to_world, cameraRay));

    float3 color = background;
    
    // Track the closest solid surface hit by this ray.
    // The nearest hit determines the surface color and where cloud sampling stops.
    float closestT = 1e30;

    for (int i = 0; i < num_shapes; i++) {
        Shape shape = shapes[i];
                if (shape.type == ShapeType::TriangleMesh) {
            TriangleMesh mesh = meshes[shape.index];
            float3 localOrigin = xform_pt(shape.world_to_obj, rayOrigin);
            float3 localDir = xform_vec(shape.world_to_obj, rayDir);

            for (uint face = mesh.triangle_begin; face < mesh.triangle_end; face++) {
                uint3 indices = triangles[face];
                float3 p0 = vertices[mesh.vertex_offset + indices.x];
                float3 p1 = vertices[mesh.vertex_offset + indices.y];
                float3 p2 = vertices[mesh.vertex_offset + indices.z];

                float3 barycentric;
                float t;
                if (intersect_tri(p0, p1, p2, localOrigin, localDir,
                                  EPSILON, closestT, barycentric, t)) {
                    closestT = t;
                    color = shape.Kd;

                    float3 hit = localOrigin + t * localDir;
                    if (hit.y <= -1.05 + EPSILON) {
                        color = float3(0.045, 0.07, 0.04); // Ground
                    } else if (hit.y > 0.12) {
                        color = float3(0.12, 0.045, 0.032); // Roof
                    } else if (abs(hit.z + 4.2) < EPSILON &&
                               hit.x > -0.53 && hit.x < -0.13 &&
                               hit.y > -0.63 && hit.y < -0.28) {
                        color = float3(1.0, 0.55, 0.13); // Lit window
                    }
                }
            }
            continue;
        }
        if (shape.type != ShapeType::Sphere) {
            continue;
        }

        Sphere sphere = spheres[shape.index];

        // Test the ray in the sphere's object space.
        float3 origin = xform_pt(shape.world_to_obj, rayOrigin) - sphere.center;
        float3 direction = xform_vec(shape.world_to_obj, rayDir);

        float a = dot(direction, direction);
        float b = 2.0 * dot(origin, direction);
        float c = dot(origin, origin) - sphere.radius * sphere.radius;

        // Reuse the quadratic solver in renderer_common.slang.
        float2 roots;
        if (solve_quadratic(a, b, c, roots)) {
            float t = min(roots.x, roots.y);
            if (t <= EPSILON) {
                t = max(roots.x, roots.y);
            }
            if (t > EPSILON && t < closestT) {
                closestT = t;
                color = shape.Kd;
            }
        }
    }
    if (progress > 0.0) {
        float cutoffY = 2.0 - progress * (2.0 + 1.05);
        for(int i = 0; i < num_bolt_segments; i++){
            float3 A = bolt_points[2 * i];
            float3 B = bolt_points[2 * i + 1];

            if(A.y < cutoffY){continue;}
            if(B.y < cutoffY){
                float f = (A.y - cutoffY) / (A.y - B.y);
                B = A + f * (B - A);
            }

            float tRay;
            float dist = raySegmentDistance(rayOrigin, rayDir, A, B, tRay);
            
            if(dist < 0.03 && tRay < closestT){
                color = float3(0.85, 0.9, 1.0);
                closestT = tRay;

            }
        }
    }

    // Find where the ray enters and exits a sphere enclosing the cloud.
    float3 cloudCenter = float3(0.65 + 0.25 * time, 1.70, -6.0);
    float cloudRadius = 2.6;
    float3 offset = rayOrigin - cloudCenter;
    float halfB = dot(offset, rayDir);
    float discriminant =
        halfB * halfB - dot(offset, offset) + cloudRadius * cloudRadius;

    if (discriminant > 0.0) {
        float root = sqrt(discriminant);
        float startT = max(0.0, -halfB - root);
        float endT = min(closestT, -halfB + root);

        if (endT > startT) {
            const int stepCount = 64;
            float stepLength = (endT - startT) / float(stepCount);
            float totalDensity = 0.0;

            for (int i = 0; i < stepCount; i++) {
                float t = startT + (float(i) + 0.5) * stepLength;
                float3 p = rayOrigin + t * rayDir;
                totalDensity += cloudDensity(p - cloudCenter) * stepLength;
            }

            float opacity = 1.0 - exp(-2.2 * totalDensity);
            float3 cloudColor = float3(0.24, 0.29, 0.39);
            color = lerp(color, cloudColor, opacity);
        }
    }

    image[tid] = float4(color, 1.0);
}
