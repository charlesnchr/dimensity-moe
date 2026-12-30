// Stand-ins for Android's buffers, so that layer.cpp can compile networks on a PC. They are never called there.
#pragma once
#include <cstdint>
#include <cstddef>
typedef struct AHardwareBuffer AHardwareBuffer; struct ARect;
struct AHardwareBuffer_Desc{uint32_t width,height,layers,format;uint64_t usage; uint32_t stride,rfu0;uint64_t rfu1;};
enum{AHARDWAREBUFFER_FORMAT_BLOB=33,AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN=3,AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN=48,AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER=1<<24};
extern "C" { inline int AHardwareBuffer_allocate(const AHardwareBuffer_Desc*,AHardwareBuffer**){return 1;} inline int AHardwareBuffer_lock(AHardwareBuffer*,uint64_t,int,const ARect*,void**){return 1;} inline int AHardwareBuffer_unlock(AHardwareBuffer*,int*){return 1;} inline void AHardwareBuffer_release(AHardwareBuffer*){} }
