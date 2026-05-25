#include<immintrin.h>
#include<vector>
#include<omp.h>
#include<cmath>
#include<fmt/core.h>


float productoPunto (const std::vector<float>& x, const std::vector<float>& y){
    size_t n = x.size(); 
    __m256 acum = _mm256_setzero_ps();
    size_t i = 0;
    for (i ; i +7 < n; i += 8) {
        __m256 vx = _mm256_loadu_ps(&x[i]);
        __m256 vy = _mm256_loadu_ps(& y[i]);
        __m256 multiplicar = _mm256_mul_ps(vx,vy);
        acum = _mm256_add_ps(acum, multiplicar);
    }
    float temp [8];
    _mm256_storeu_ps(temp, acum);
    float resultado = 0.0f;
    for (int j = 0; j<8; j++){
        resultado += temp[j];
    }
    for(i; i<n;i++){
        resultado += x[i] * y[i];
    }
    return resultado;
}
float productoPuntoOpenMP(const std::vector<float>& x, const std::vector<float>& y){
    int max_Threads = omp_get_max_threads();
    std:: vector<float> suma_thread(max_Threads, 0.0f);
    #pragma omp parallel
    {
        int thread_count = omp_get_num_threads();
        int thread_id = omp_get_thread_num();
        int delta =std::ceil(x.size()/thread_count);
        int start = thread_id * delta;
        int end = (thread_id +1)*delta;
        end = std::min(end,(int) x.size());
        if(thread_id  == thread_count-1){
            end = x.size();
        }
        float suma = 0.0f;
        for(int i = start; i<end; ++i){
            suma +=x[i]*y[i];
        }
        suma_thread[thread_id] = suma;
    }
    
    float resultado = 0.0f;
    for (float sumParcial : suma_thread){
        resultado += sumParcial;
    }
    return resultado;
}

int main()
{
    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> y = {8.0f, 7.0f, 6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f};
    float resultado = productoPunto(x, y);
    float resultadoOpenMP = productoPuntoOpenMP(x, y);
    fmt::print("Producto punto (AVX): {}\n", resultado);
    fmt::print("Producto punto (OpenMP): {}\n", resultadoOpenMP);
    return 0;
}
