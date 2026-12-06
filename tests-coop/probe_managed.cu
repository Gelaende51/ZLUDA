#include <cuda_runtime.h>
#include <stdio.h>
int main(void){
  unsigned n=8; float *a=NULL,*b=NULL;
  cudaError_t e=cudaMallocManaged(&a,n*sizeof(float));
  printf("alloc %s ptr %p\n", cudaGetErrorString(e), (void*)a);
  e=cudaMallocManaged(&b,sizeof(float));
  printf("alloc2 %s ptr %p\n", cudaGetErrorString(e), (void*)b);
  for(unsigned i=0;i<n;i++) a[i]=1.0f+i;
  printf("host: ");
  for(unsigned i=0;i<n;i++) printf("%g ", a[i]);
  printf("\n");
  /* touch device: memset */
  e=cudaMemset(a,0,n*sizeof(float));
  printf("memset %s\n", cudaGetErrorString(e));
  e=cudaDeviceSynchronize(); printf("sync %s\n", cudaGetErrorString(e));
  printf("after memset: ");
  for(unsigned i=0;i<n;i++) printf("%g ", a[i]);
  printf("\n");
  return 0;
}
