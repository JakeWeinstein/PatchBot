#pragma once
#include "mathhelp.cpp"
#include <Accelerate/Accelerate.h>
#include <vector>
#include "subModel.cpp"

class attentionBlock: public subModel{
    private:
    Matrix W_K;
    Matrix W_Q;
    Matrix W_V;
    Matrix K;
    Matrix Q;
    Matrix V;
    Matrix H;
    Matrix S;
    Matrix X;
    size_t attentionDim;
    size_t modelDim;

    public:
    attentionBlock(size_t attentionDim, size_t modelDim, std::mt19937& gen):
    W_K(modelDim,attentionDim,gen),
    W_Q(modelDim,attentionDim,gen),
    W_V(modelDim,attentionDim,gen),
    K(0,0),
    Q(0,0),
    V(0,0),
    H(0,0),
    S(0,0),
    X(0,0),
    attentionDim(attentionDim),
    modelDim(modelDim)
    {}

    Matrix forward(Matrix& input) override{
        X = input;
        K = Matrix(input.rows,attentionDim);
        Q = Matrix(input.rows,attentionDim);
        V = Matrix(input.rows,attentionDim);
        H = Matrix(input.rows,attentionDim);
        S = Matrix(input.rows,input.rows);
        //K=X*W_K
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,input.rows,attentionDim,modelDim,1.0f,input.mat.data(),input.cols,W_K.mat.data(),attentionDim,0.0f,K.mat.data(),attentionDim);
        //Q=X*W_Q
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,input.rows,attentionDim,modelDim,1.0f,input.mat.data(),input.cols,W_Q.mat.data(),attentionDim,0.0f,Q.mat.data(),attentionDim);
        //V=X*W_V
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,input.rows,attentionDim,modelDim,1.0f,input.mat.data(),input.cols,W_V.mat.data(),attentionDim,0.0f,V.mat.data(),attentionDim);

        //S=Q*K^T/sqrt(d)
        const float invRootattentionDim = 1.0f/std::sqrtf(static_cast<float>(attentionDim));
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,input.rows,input.rows,attentionDim,invRootattentionDim,Q.mat.data(),attentionDim,K.mat.data(),attentionDim,0.0f,S.mat.data(),input.rows);
        for (size_t i=0;i<input.rows;i++){
            for (size_t j=i+1;j<input.rows;j++){
                S[i,j]=-INFINITY;
            }
        }
        //A=rowWiseSoftMax(S)
        S.inPlaceRowWiseSoftMax();

        //H=AV
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,input.rows,attentionDim,input.rows,1.0f,S.mat.data(),input.rows,V.mat.data(),attentionDim,0.0f,H.mat.data(),attentionDim);

        return H;
    }
    Matrix backward(Matrix& correct,float eta) override{
        Matrix dA(X.rows,X.rows);
        Matrix dV(X.rows,attentionDim);

        //dA=dH*V^T
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,correct.rows,V.rows,correct.cols,1.0f,correct.mat.data(),correct.cols,V.mat.data(),V.cols,0.0f,dA.mat.data(),dA.cols);
        //dV=A^T*dH
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,S.cols,correct.cols,S.rows,1.0f,S.mat.data(),S.cols,correct.mat.data(),correct.cols,0.0f,dV.mat.data(),dV.cols);

        std::vector<float> c(S.rows,0);
        for (size_t r = 0;r<S.rows;r++){
            for (size_t col = 0; col<S.cols;col++){
                c[r]+=S[r,col]*dA[r,col];
            }
        }
        //Calculate dS
        for (size_t r = 0;r<S.rows;r++){
            for (size_t col = 0; col<S.cols;col++){
                dA[r,col]=S[r,col]*(dA[r,col]-c[r]);
            }
        }
        const float invRootattentionDim = 1.0f/std::sqrtf(static_cast<float>(attentionDim));

        Matrix dQ(X.rows,attentionDim);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,dA.rows,K.cols,dA.cols,invRootattentionDim,dA.mat.data(),dA.cols,K.mat.data(),K.cols,0.0f,dQ.mat.data(),dQ.cols);
        Matrix dK(X.rows,attentionDim);
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,dA.cols,K.cols,dA.rows,invRootattentionDim,dA.mat.data(),dA.cols,Q.mat.data(),Q.cols,0.0f,dK.mat.data(),dK.cols);

        Matrix dW_Q(modelDim,attentionDim);
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,X.cols,attentionDim,X.rows,1.0f,X.mat.data(),X.cols,dQ.mat.data(),dQ.cols,0.0f,dW_Q.mat.data(),dW_Q.cols);
        Matrix dW_K(modelDim,attentionDim);
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,X.cols,attentionDim,X.rows,1.0f,X.mat.data(),X.cols,dK.mat.data(),dK.cols,0.0f,dW_K.mat.data(),dW_K.cols);
        Matrix dW_V(modelDim,attentionDim);
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,X.cols,attentionDim,X.rows,1.0f,X.mat.data(),X.cols,dV.mat.data(),dV.cols,0.0f,dW_V.mat.data(),dW_V.cols);

        Matrix dX(X.rows,modelDim);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,dQ.rows,W_Q.rows,dQ.cols,1.0f,dQ.mat.data(),dQ.cols,W_Q.mat.data(),W_Q.cols,0.0f,dX.mat.data(),dX.cols);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,dK.rows,W_K.rows,dK.cols,1.0f,dK.mat.data(),dK.cols,W_K.mat.data(),W_K.cols,1.0f,dX.mat.data(),dX.cols);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,dQ.rows,W_V.rows,dV.cols,1.0f,dV.mat.data(),dV.cols,W_V.mat.data(),W_V.cols,1.0f,dX.mat.data(),dX.cols);

        for (size_t i = 0;i<W_Q.mat.size();i++){
            W_Q.mat[i] -= eta*dW_Q.mat[i];
            W_K.mat[i] -= eta*dW_K.mat[i];
            W_V.mat[i] -= eta*dW_V.mat[i];
        }
        return dX;
    }
};