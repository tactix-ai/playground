#include <cstdio>
#include <cuda_runtime.h>
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s (%d)\n", #call,cudaGetErrorString(e),int(e)); return 1; } } while(0)
__global__ void write_answer(int *dst) { *dst = 42; }
int main() {
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop,0));
    std::printf("GPU=%s cc=%d.%d\n",prop.name,prop.major,prop.minor);
    int *dev = nullptr, answer = -1;
    CHECK(cudaMalloc(&dev,sizeof(int)));
    write_answer<<<1,1>>>(dev);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(&answer,dev,sizeof(int),cudaMemcpyDeviceToHost));
    CHECK(cudaFree(dev));
    std::printf("answer=%d\n",answer);
    return answer==42?0:2;
}
