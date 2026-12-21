#pragma once
#pragma once
#include <Accelerate/Accelerate.h>
#include "mathhelp.cpp"
#include <cmath>
#include <cassert>
#include <algorithm>
#include "subModel.cpp"

class outputBlock: public subModel{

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

    outputBlock(size_t inDim, size_t outDim, std::mt19937& gen)
    : weightMatTranspose(inDim, outDim, gen),
      biasVec(outDim),
      inDim(inDim),
      outDim(outDim)
    {}
    Matrix forward(Matrix& inMat) override{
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
        return layerOut;
    }
    Matrix backward(Matrix& backOut,const float eta) override{
        assert(forwardHasRun);
        //Compute derivitive of activation * the layer output
        for (size_t i=0;i<backOut.mat.size();i++){
            backOut.mat[i] = layerOut.mat[i]-backOut.mat[i];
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
    float calculateCrossEntropy(size_t correctIndex, const Matrix& predicted) override{
        return -std::logf(predicted.mat[(predicted.rows-1)*predicted.cols + correctIndex]);
    }
};