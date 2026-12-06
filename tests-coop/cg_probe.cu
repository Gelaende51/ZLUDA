#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__global__ void probe(int *out) {
    cg::grid_group g = cg::this_grid();
    g.sync();
    out[blockIdx.x] = 1;
}
