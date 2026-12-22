#pragma once
#pragma once
#include <Accelerate/Accelerate.h>
#include "mathhelp.cpp"
#include <cmath>
#include <cassert>
#include <algorithm>
#include "subModel.cpp"

class outputBlock{

    private:
    Matrix weightMatTranspose;
    Vec biasVec;
    Matrix prevLayerIn;
    Matrix preActiveOut;
    Matrix layerOut;
    bool forwardHasRun=false;
    size_t lastRunTokenCt;

    public:
    size_t inDim;
    size_t outDim;

    outputBlock(size_t inDim, size_t outDim, std::mt19937& gen)
    : weightMatTranspose(inDim, outDim, gen),
      biasVec(outDim),
      layerOut(1,outDim),
      lastRunTokenCt(0),
      inDim(inDim),
      outDim(outDim)
    {}
    Matrix forward(Matrix& inMat){
        assert(inMat.cols == inDim);
        lastRunTokenCt=inMat.rows;
        prevLayerIn = inMat;
        forwardHasRun=true;
        //broadcast bias to whole outmatrix
        for (size_t castIdx = 0; castIdx<layerOut.rows; castIdx++){
            std::copy(biasVec.vecData.begin(),biasVec.vecData.end(),layerOut.mat.begin() + castIdx*outDim);
        }
        //operate on only the last row of inMat
        cblas_sgemm(CblasRowMajor, CblasNoTrans,CblasNoTrans, 1, outDim, inDim, 1.0f, inMat.mat.data()+inMat.cols*(inMat.rows-1), inDim, weightMatTranspose.mat.data(),outDim,1.0f,layerOut.mat.data(),outDim);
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
    Matrix backward(Matrix& backOut,const float eta){
        assert(forwardHasRun);
        //Compute derivitive of activation * the layer output
        for (size_t i=0;i<backOut.cols;i++){
            backOut[backOut.rows-1,i] = layerOut.mat[i]-backOut[backOut.rows-1,i];
        }
        //Compute weight gradient

        //Compute output for previous layer
        Matrix dX(lastRunTokenCt,weightMatTranspose.rows);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,backOut.rows,weightMatTranspose.rows,backOut.cols,1.0f,backOut.mat.data(),backOut.cols,weightMatTranspose.mat.data(),weightMatTranspose.cols,0.0f,dX.mat.data()+dX.cols*(dX.rows-1),dX.cols);

        //Update weights
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,inDim,outDim,1,-eta,prevLayerIn.mat.data()+prevLayerIn.cols*(prevLayerIn.rows-1),prevLayerIn.cols,backOut.mat.data(),backOut.cols,1.0f,weightMatTranspose.mat.data(),weightMatTranspose.cols);

        std::vector<float> ones(backOut.rows, 1.0f);
        cblas_sgemv(CblasRowMajor, CblasTrans,backOut.rows, backOut.cols, -eta, backOut.mat.data(), backOut.cols, ones.data(), 1, 1.0f, biasVec.vecData.data(), 1); 

        return dX;
    }
    float calculateCrossEntropy(size_t correctIndex, const Matrix& predicted){
        return -std::logf(predicted.mat[(predicted.rows-1)*predicted.cols + correctIndex]);
    }
};