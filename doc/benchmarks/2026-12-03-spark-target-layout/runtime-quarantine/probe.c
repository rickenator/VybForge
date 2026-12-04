#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void __vyb_pool_free(void*);
extern size_t vyb_strq_count;

// The standalone allocator probe never creates a Vyb closure.
void __vyb_closure_release(void* env) {
    if (env) abort();
}

static void* retire_buffers(void* iterations) {
    for (size_t i = 0; i < (uintptr_t)iterations; ++i) {
        const size_t bytes = 24 + (i % 15) * 8;
        void* buffer = malloc(bytes);
        if (!buffer) return (void*)1;
        memset(buffer, 0, bytes);
        __vyb_pool_free(buffer);
        if (i % 11 == 0) __vyb_pool_free(buffer);
    }
    return NULL;
}

int main(int argc, char** argv) {
    const int threads = argc == 2 ? atoi(argv[1]) : 1;
    const uintptr_t per_thread = 150000;
    pthread_t workers[8];
    if (threads < 1 || threads > 8) return 1;
    struct timespec begin, end;
    clock_gettime(CLOCK_MONOTONIC, &begin);
    for (int i = 0; i < threads; ++i) {
        if (pthread_create(&workers[i], NULL, retire_buffers, (void*)per_thread)) return 2;
    }
    for (int i = 0; i < threads; ++i) {
        void* result = NULL;
        if (pthread_join(workers[i], &result) || result) return 3;
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    const double seconds = end.tv_sec - begin.tv_sec + (end.tv_nsec - begin.tv_nsec) * 1e-9;
    printf("QUARANTINE workers=%d buffers=%zu retained=%zu seconds=%.6f\n",
           threads, per_thread * threads, vyb_strq_count, seconds);
    return vyb_strq_count == 65536 ? 0 : 4;
}
