#include "nn.h"
#include "mico_quant.h"
#include "profile.h"
#include <math.h>

extern long SOFTMAX_TIMER;

void softmax(float* x, int size) {
    long start = MiCo_time();
    // find max value (for numerical stability)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    // exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    // normalize
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
    long end = MiCo_time();
    SOFTMAX_TIMER += end - start;
}

void MiCo_multihead_attention_f32(
    Tensor2D_F32* output,           // [n_heads, head_size] - output buffer
    const Tensor2D_F32* query,     // [n_heads, head_size] - query vectors
    float* key_cache,         // key cache buffer
    float* value_cache,       // value cache buffer
    float* att_buffer,              // [n_heads, seq_len] - attention scores buffer
    const int pos,                  // current position
    const MiCo_MHA_Config* cfg      // MHA configuration
){
    const int n_heads = cfg->n_heads;
    const int head_size = cfg->head_size;
    const int kv_dim = cfg->kv_dim;
    const int kv_mul = cfg->kv_mul;
    const int seq_len = cfg->seq_len;

    const float scale = 1.0f / sqrtf((float)head_size);

    // Temporary bias (none)
    Tensor1D_F32 Tb = { .shape = {0}, .data = NULL };

    int h;
    for (h = 0; h < n_heads; h++) {
        // get the query vector for this head
        float* q = query->data + h * head_size;
        // attention scores for this head
        float* att = att_buffer + h * seq_len;
        // iterate over all timesteps, including the current one
        for (int t = 0; t <= pos; t++) {
            // get the key vector for this head and at this timestep
            float* k = key_cache + t * kv_dim + (h / kv_mul) * head_size;
            // calculate the attention score as the dot product of q and k
            float score = 0.0f;
            for (int i = 0; i < head_size; i++) {
                score += q[i] * k[i];
            }
            score /= sqrtf(head_size);
            // save the score to the attention buffer
            att[t] = score;
        }

        // softmax the scores to get attention weights, from 0..pos inclusively
        softmax(att, pos + 1);

        // weighted sum of the values, store back into xb
        float* xb = output->data + h * head_size;
        for(int i = 0; i < head_size; i++){
            xb[i] = 0.0f;
        }

        for (int t = 0; t <= pos; t++) {
            // get the value vector for this head and at this timestep
            float* v = value_cache + t * kv_dim + (h / kv_mul) * head_size;
            // get the attention weight for this timestep
            float a = att[t];
            // accumulate the weighted value into xb
            for (int i = 0; i < head_size; i++) {
                xb[i] += a * v[i];
            }
        }
    }

    return;
}

#ifdef VERIFY_AV_BLOCK
static float max_abs_diff(const float* a, const float* b, int n){
    float maxd = 0.0f;
    for(int i = 0; i < n; i++){
        float d = a[i] - b[i];
        if(d < 0) d = -d;
        if(d > maxd) maxd = d;
    }
    return maxd;
}
#endif

void MiCo_multihead_attention_f32_kv8(
    Tensor2D_F32* output,           // [n_heads, head_size] - output buffer
    const Tensor2D_F32* query,     // [n_heads, head_size] - query vectors
    int8_t* key_cache,        // key cache buffer
    int8_t* value_cache,      // value cache buffer
    float* key_scales,       // key scales buffer
    float* value_scales,     // value scales buffer
    float* att_buffer,             // [n_heads, seq_len] - attention scores buffer
    const int pos,                 // current position
    const MiCo_MHA_Config* cfg     // MHA configuration
){
    extern long ATTN_QK_DOT_TIMER;
    extern long ATTN_AV_ACC_TIMER;

    const int n_heads = cfg->n_heads;
    const int head_size = cfg->head_size;
    const int kv_dim = cfg->kv_dim;
    const int kv_mul = cfg->kv_mul;
    const int seq_len = cfg->seq_len;

    const float attn_scale = 1.0f / sqrtf((float)head_size);

    for (int h = 0; h < n_heads; h++) {
        float* q = query->data + h * head_size;
        float* att = att_buffer + h * seq_len;
        float* xb = output->data + h * head_size;
        int8_t q_int8[head_size] __attribute__((aligned(4)));

        long qk_start = MiCo_time();
        float q_scale = __FP32toQ8((qbyte*)q_int8, q, head_size);
        for (int t = 0; t <= pos; t++) {
            int8_t* k = key_cache + t * kv_dim + (h / kv_mul) * head_size;
#ifdef __riscv
            extern int32_t dot_i8_32(const int8_t* q, const int8_t* k);
            int32_t acc = dot_i8_32(q_int8, k);
#else
            int32_t acc = 0;
            for (int i = 0; i < head_size; i++)
                acc += (int32_t)q_int8[i] * (int32_t)k[i];
#endif
            att[t] = (float)acc * q_scale * key_scales[t] * attn_scale;
        }
        ATTN_QK_DOT_TIMER += MiCo_time() - qk_start;

        softmax(att, pos + 1);

        long av_start = MiCo_time();
        for (int i = 0; i < head_size; i++) {
            xb[i] = 0.0f;
        }

        float av_scales_buf[pos + 1];
        for (int t = 0; t <= pos; t++)
            av_scales_buf[t] = att[t] * value_scales[t];
#ifdef __riscv
        for (int i = 0; i < head_size; i += 16) {
            float x0=xb[i+0],x1=xb[i+1],x2=xb[i+2],x3=xb[i+3];
            float x4=xb[i+4],x5=xb[i+5],x6=xb[i+6],x7=xb[i+7];
            float x8=xb[i+8],x9=xb[i+9],x10=xb[i+10],x11=xb[i+11];
            float x12=xb[i+12],x13=xb[i+13],x14=xb[i+14],x15=xb[i+15];
            for (int t = 0; t <= pos; t++) {
                float av_scale = av_scales_buf[t];
                int8_t* v = value_cache + t * kv_dim + (h / kv_mul) * head_size + i;
                x0+=av_scale*v[0];  x1+=av_scale*v[1];
                x2+=av_scale*v[2];  x3+=av_scale*v[3];
                x4+=av_scale*v[4];  x5+=av_scale*v[5];
                x6+=av_scale*v[6];  x7+=av_scale*v[7];
                x8+=av_scale*v[8];  x9+=av_scale*v[9];
                x10+=av_scale*v[10]; x11+=av_scale*v[11];
                x12+=av_scale*v[12]; x13+=av_scale*v[13];
                x14+=av_scale*v[14]; x15+=av_scale*v[15];
            }
            xb[i+0]=x0;  xb[i+1]=x1;  xb[i+2]=x2;  xb[i+3]=x3;
            xb[i+4]=x4;  xb[i+5]=x5;  xb[i+6]=x6;  xb[i+7]=x7;
            xb[i+8]=x8;  xb[i+9]=x9;  xb[i+10]=x10; xb[i+11]=x11;
            xb[i+12]=x12; xb[i+13]=x13; xb[i+14]=x14; xb[i+15]=x15;
        }
#else
        for (int t = 0; t <= pos; t++) {
            int8_t* v = value_cache + t * kv_dim + (h / kv_mul) * head_size;
            float av_scale = av_scales_buf[t];
            for (int i = 0; i < head_size; i++)
                xb[i] += av_scale * v[i];
        }
#endif
        ATTN_AV_ACC_TIMER += MiCo_time() - av_start;

#ifdef VERIFY_AV_BLOCK
        // 用原始方法重新计算，对比结果
        float xb_ref[32];
        for(int i = 0; i < head_size; i++) xb_ref[i] = 0.0f;
        for(int t = 0; t <= pos; t++){
            int8_t* v = value_cache + t * kv_dim + (h / kv_mul) * head_size;
            float av_scale = att[t] * value_scales[t];
            for(int i = 0; i < head_size; i++)
                xb_ref[i] += av_scale * v[i];
        }
        float diff = max_abs_diff(output->data + h * head_size, xb_ref, head_size);
        if(diff > 1e-4f){
            printf("AV BLOCK MISMATCH head=%d diff=%f\n", h, diff);
        }
#endif
    }
    return;
}
