#pragma once
#include <Accelerate/Accelerate.h>
#include "mathhelp.cpp"
#include <cmath>
#include <cassert>
#include <stdexcept>
#include <algorithm>

enum class ActivationType{
    none,
    softmax,
    relu,
    tanh,
    gelu
};

class mlpLayer{
    private:
    
    Matrix weightMatTranspose;
    Vec biasVec;
    Matrix prevLayerIn;
    Matrix preActiveOut;
    Matrix layerOut;
    bool forwardHasRun=false;

    public:
    size_t inDim;
    size_t outDim;
    ActivationType actType;
    mlpLayer(size_t inDim, size_t outDim, ActivationType actType, std::mt19937& gen)
    : weightMatTranspose(inDim, outDim, gen),
      biasVec(outDim),
      inDim(inDim),
      outDim(outDim),
      actType(actType)
    {}
    Matrix forward(const Matrix& inMat){
        assert(inMat.cols == inDim);
        prevLayerIn = inMat;
        forwardHasRun=true;
        layerOut = Matrix(inMat.rows,outDim);
        //broadcast bias to whole outmatrix
        for (size_t castIdx = 0; castIdx<layerOut.rows; castIdx++){
            std::copy(biasVec.vecData.begin(),biasVec.vecData.end(),layerOut.mat.begin() + castIdx*outDim);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans,CblasNoTrans, inMat.rows, outDim, inDim, 1.0f, inMat.mat.data(), inDim, weightMatTranspose.mat.data(),outDim,1.0f,layerOut.mat.data(),outDim);
        preActiveOut = layerOut;
        switch (actType){
            case ActivationType::relu:
                for (float& val : layerOut.mat){
                    val = std::max(val,0.0f);
                }
                break;
            case ActivationType::tanh:
                for (float& val : layerOut.mat){
                    val = std::tanh(val);
                }
                break;
            case ActivationType::gelu:{
                const float c = std::sqrt(2.0f / float(M_PI));
                for (float& val:layerOut.mat){  
                    val = 0.5f * val * (1.0f + std::tanh(c * (val + 0.044715f * val * val * val)));
                }
                break;
            }
            case ActivationType::none:
                break;
            case ActivationType::softmax:
                //fill in softmax here
                auto maxel = std::max_element(layerOut.mat.begin(),layerOut.mat.end());
                float maxval = *maxel;
                float expsum = 0;
                for (float& val:layerOut.mat){
                    val = std::exp(val-maxval);
                    expsum+=val;
                }
                for (float& val:layerOut.mat){
                    val/=expsum;
                }
                break;
            }
            
        return layerOut;
    }
    Matrix backward(Matrix& backOut,const float eta){
        assert(forwardHasRun);
        //Compute derivitive of activation * the layer output
        switch (actType){
            case ActivationType::gelu:{
                const float c = std::sqrt(2.0f/3.1415926535f);
                for (size_t i = 0; i < backOut.mat.size(); ++i) {
                    const float z = preActiveOut.mat[i];
                    const float t = std::tanh(c * (z + 0.044715f*z*z*z));
                    backOut.mat[i] *= 0.5f*(1+t) + 0.5f*z*(1-t*t)*c*(1 + 3*0.044715f*z*z);
                }
                break;
            }
            case ActivationType::none:{
                break;
            }
            case ActivationType::softmax:{
                for (size_t i=0;i<backOut.mat.size();i++){
                    backOut.mat[i] = layerOut.mat[i]-backOut.mat[i];
                }
                break;
            }
            default:
                throw std::runtime_error("not implemented");
        }
        //Compute weight gradient

        //Compute output for previous layer
        Matrix dX(backOut.rows,weightMatTranspose.rows);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,backOut.rows,weightMatTranspose.rows,backOut.cols,1.0f,backOut.mat.data(),backOut.cols,weightMatTranspose.mat.data(),weightMatTranspose.cols,0.0f,dX.mat.data(),dX.cols);

        //Update weights
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,inDim,outDim,prevLayerIn.rows,-eta,prevLayerIn.mat.data(),prevLayerIn.cols,backOut.mat.data(),backOut.cols,1.0f,weightMatTranspose.mat.data(),weightMatTranspose.cols);

        std::vector<float> ones(backOut.rows, 1.0f);
        cblas_sgemv(CblasRowMajor, CblasTrans,backOut.rows, backOut.cols, -eta, backOut.mat.data(), backOut.cols, ones.data(), 1, 1.0f, biasVec.vecData.data(), 1); 

        return dX;   
    }
};

