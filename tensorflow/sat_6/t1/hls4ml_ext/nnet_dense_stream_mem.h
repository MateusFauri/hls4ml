#ifndef NNET_DENSE_STREAM_MEM_H_
#define NNET_DENSE_STREAM_MEM_H_

// nnet::dense (nnet_dense_stream.h do backend Vitis, hls4ml 1.3), só a Strategy Resource, com o vetor de entrada em LUTRAM em vez de registradores.
// O kernel Resource com reuse_factor >= n_in lê uma entrada por ciclo, então o vetor cabe numa memória
// com data_T::size bancos (o DataPrepare escreve um pixel inteiro por ciclo). É como o inputBuf da MVAU
// do FINN, só que em memória. Registrado por ../extensao_hls4ml.py (register_source).

#include "nnet_dense_stream.h"

namespace nnet {

template <class data_T, class res_T, typename CONFIG_T>
void dense_mem(hls::stream<data_T> &data_stream, hls::stream<res_T> &res_stream,
               typename CONFIG_T::weight_t weights[CONFIG_T::n_in * CONFIG_T::n_out],
               typename CONFIG_T::bias_t biases[CONFIG_T::n_out]) {
    #pragma HLS INLINE recursive

    typename data_T::value_type data[CONFIG_T::n_in];
    const int pack = data_T::size;
    #pragma HLS ARRAY_PARTITION variable=data cyclic factor=pack
    #pragma HLS BIND_STORAGE variable=data type=ram_2p impl=lutram

    typename res_T::value_type res[CONFIG_T::n_out];
    #pragma HLS ARRAY_PARTITION variable=res complete

    data_prepare<data_T, CONFIG_T>(data_stream, data);
    dense_resource_wrapper<typename data_T::value_type, typename res_T::value_type, CONFIG_T>(data, res, weights, biases);
    res_write<res_T, CONFIG_T>(res, res_stream);
}

} // namespace nnet

#endif
