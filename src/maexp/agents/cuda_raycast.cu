// Batched first-hit DDA. Geometry uses doubles and --fmad=false to match NumPy.
#include <cuda_runtime.h>
#include <cmath>

__device__ void maximum(double* address, double value) {
    auto bits = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = atomicCAS(bits, 0ULL, 0ULL), assumed;
    while (__longlong_as_double(old) < value) {
        assumed = old;
        old = atomicCAS(bits, assumed, __double_as_longlong(value));
        if (old == assumed) break;
    }
}

__global__ void initialize(double* reach, int* seen, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) { reach[i] = -INFINITY; seen[i] = 0; }
}

__global__ void trace(const unsigned char* occupied, const double* directions,
                      const double* centers, const double* polygons, const long long* excluded,
                      int agents, int beams, int bodies, int nx, int ny,
                      double ox, double oy, double resolution, double range,
                      double* reach, int* seen, unsigned char* dynamic, float* hits) {
    int ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= agents * beams) return;
    int agent = ray / beams, beam = ray % beams, offset = agent * nx * ny;
    double cx = centers[2*agent], cy = centers[2*agent+1];
    double dx = directions[2*beam], dy = directions[2*beam+1];
    int x = (int)floor((cx-ox)/resolution), y = (int)floor((cy-oy)/resolution);
    dynamic[ray] = 0; hits[2*ray] = hits[2*ray+1] = 0;
    if (x < 0 || x >= nx || y < 0 || y >= ny) return;
    double moving = INFINITY;
    for (int body=0; body<bodies; ++body) {
        if (body == excluded[agent]) continue;
        double enter = 0, leave = INFINITY;
        bool valid = true;
        for (int edge=0; edge<4; ++edge) {
            int base = body*8, next = (edge+1)%4;
            double px = polygons[base+2*edge], py = polygons[base+2*edge+1];
            double normal_x = polygons[base+2*next+1]-py;
            double normal_y = px-polygons[base+2*next];
            double bound = normal_x*(px-cx) + normal_y*(py-cy);
            double denominator = dx*normal_x + dy*normal_y;
            if (fabs(denominator) < 1e-12) {
                if (bound < 0) valid = false;
            } else if (denominator < -1e-12) enter = fmax(enter,bound/denominator);
            else if (denominator > 1e-12) leave = fmin(leave,bound/denominator);
        }
        if (valid && enter <= leave+1e-12) moving = fmin(moving,enter);
    }
    double limit = fmin(range,moving), stationary = INFINITY, entry = 0;
    int sx = (dx > 0)-(dx < 0), sy = (dy > 0)-(dy < 0);
    double tx = dx == 0 ? INFINITY : (ox+(x+(sx>0))*resolution-cx)/dx;
    double ty = dy == 0 ? INFINITY : (oy+(y+(sy>0))*resolution-cy)/dy;
    double ix = dx == 0 ? INFINITY : resolution/fabs(dx);
    double iy = dy == 0 ? INFINITY : resolution/fabs(dy);
    double gx = (cx-ox)/resolution, gy = (cy-oy)/resolution;
    bool edge_x = fabs(gx-round(gx)) < 1e-12, edge_y = fabs(gy-round(gy)) < 1e-12;
    for (int step=0; step<2*(int)ceil(range/resolution)+4; ++step) {
        if (x<0 || x>=nx || y<0 || y>=ny || entry>limit+1e-12) break;
        int id = x*ny+y;
        bool blocked = occupied[id];
        if (blocked) atomicExch(seen+offset+id,1);
        if (edge_x && dx==0 && x>0 && occupied[(x-1)*ny+y]) {
            blocked = true; atomicExch(seen+offset+(x-1)*ny+y,1);
        }
        if (edge_y && dy==0 && y>0 && occupied[x*ny+y-1]) {
            blocked = true; atomicExch(seen+offset+x*ny+y-1,1);
        }
        if (blocked) { stationary = entry; break; }
        double next = fmin(tx,ty);
        maximum(reach+offset+id,fmin(next,limit));
        if (fabs(tx-ty)<1e-12) {
            if (x+sx>=0 && x+sx<nx && occupied[(x+sx)*ny+y] && tx<=limit+1e-12) {
                atomicExch(seen+offset+(x+sx)*ny+y,1); stationary=tx; blocked=true;
            }
            if (y+sy>=0 && y+sy<ny && occupied[x*ny+y+sy] && ty<=limit+1e-12) {
                atomicExch(seen+offset+x*ny+y+sy,1); stationary=ty; blocked=true;
            }
        }
        if (blocked) break;
        bool cross_x = tx<=next+1e-12, cross_y = ty<=next+1e-12;
        if (cross_x) { x+=sx; tx+=ix; }
        if (cross_y) { y+=sy; ty+=iy; }
        entry=next;
    }
    if (isfinite(moving) && moving<=range+1e-12 && moving<stationary-1e-12) {
        dynamic[ray]=1;
        hits[2*ray]=(float)(cx+dx*moving); hits[2*ray+1]=(float)(cy+dy*moving);
    }
}

__global__ void project(const double* free_points, const long long* free_ids, int nf,
                        const double* boundary, const long long* boundary_ids, int nb,
                        const double* cell_centers, const double* centers,
                        const double* reach, const int* seen, unsigned char* masks,
                        int agents, int cells, bool ray_cells, double range) {
    int width = nf+nb+(ray_cells ? 2*cells : 0);
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=agents*width) return;
    int a=i/width, p=i%width, offset=a*cells;
    if (p>=nf+nb+cells) { masks[i]=seen[offset+p-nf-nb-cells]!=0; return; }
    const double* points = p<nf ? free_points : p<nf+nb ? boundary : cell_centers;
    int index = p<nf ? p : p<nf+nb ? p-nf : p-nf-nb;
    double dx=points[2*index]-centers[2*a], dy=points[2*index+1]-centers[2*a+1];
    double distance=sqrt(dx*dx+dy*dy);
    if (p<nf) masks[i]=distance<=reach[offset+free_ids[index]]+1e-12;
    else if (p<nf+nb) masks[i]=seen[offset+boundary_ids[index]] && distance<=range+1e-12;
    else masks[i]=distance<=reach[offset+index]+1e-12;
}

__global__ void collisions(const double* points, const double* boundary, int agents, int count,
                           int nb, double threshold, const double* bounds, bool use_body, int* flags) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=agents*count) return;
    int a=id/count;
    double x=points[2*id], y=points[2*id+1];
    bool hit=x<bounds[0] || x>bounds[1] || y<bounds[2] || y>bounds[3];
    for (int j=0; j<nb && !hit; ++j) {
        double dx=x-boundary[2*j],dy=y-boundary[2*j+1];
        double distance=use_body ? sqrt(dx*dx+dy*dy) : (double)sqrtf((float)dx*(float)dx+(float)dy*(float)dy);
        hit=distance<threshold;
    }
    for (int j=0; j<agents*count && !hit; ++j) {
        if (j/count==a) continue;
        double dx=x-points[2*j],dy=y-points[2*j+1];
        double distance=use_body ? sqrt(dx*dx+dy*dy) : (double)sqrtf((float)dx*(float)dx+(float)dy*(float)dy);
        hit=distance<threshold;
    }
    if (hit) atomicExch(flags+a,1);
}

extern "C" int maexp_raycast(const unsigned char* occupied, const double* directions,
    const double* centers, const double* polygons, const long long* excluded,
    const double* freespace, const long long* free_ids, const double* boundary,
    const long long* boundary_ids, const double* cell_centers,
    double* reach, int* seen, unsigned char* dynamic, float* hits, unsigned char* masks,
    int agents, int beams, int bodies, int nx, int ny, int nf, int nb, int ray_cells,
    double ox, double oy, double resolution, double range, void* stream_ptr) {
    auto stream=reinterpret_cast<cudaStream_t>(stream_ptr);
    int cells=nx*ny, width=nf+nb+(ray_cells ? 2*cells : 0);
    initialize<<<(agents*cells+255)/256,256,0,stream>>>(reach,seen,agents*cells);
    trace<<<(agents*beams+127)/128,128,0,stream>>>(occupied,directions,centers,polygons,excluded,
        agents,beams,bodies,nx,ny,ox,oy,resolution,range,reach,seen,dynamic,hits);
    project<<<(agents*width+255)/256,256,0,stream>>>(freespace,free_ids,nf,boundary,boundary_ids,nb,
        cell_centers,centers,reach,seen,masks,agents,cells,ray_cells,range);
    return (int)cudaGetLastError();
}

extern "C" int maexp_collisions(const double* points, const double* boundary, const double* bounds,
    int* flags, int agents, int count, int nb, int use_body, double threshold, void* stream_ptr) {
    auto stream=reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(flags,0,agents*sizeof(int),stream);
    collisions<<<(agents*count+127)/128,128,0,stream>>>(points,boundary,agents,count,nb,threshold,bounds,use_body,flags);
    return (int)cudaGetLastError();
}
extern "C" const char* maexp_cuda_error(int code) { return cudaGetErrorString((cudaError_t)code); }
