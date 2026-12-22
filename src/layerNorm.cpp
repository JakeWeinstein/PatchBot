#pragma once
#include "mathhelp.cpp"
#include <vector>
#include "subModel.cpp"

class layerNorm : public subModel {
    private:
    Matrix normalizedMat;
    std::vector<float> invstdevs;
    std::vector<float> gamma;
    std::vector<float> beta;
    size_t inRows;
    size_t modelDim;
    public:
    layerNorm(size_t modelDim):
    normalizedMat(0,0),
    invstdevs(0),
    gamma(modelDim,1.0f),
    beta(modelDim,0.0f),
    inRows(0),
    modelDim(modelDim)
    {}
    Matrix forward(Matrix& input) override {
        float eps = 0.00001f;
        inRows = input.rows;
        std::vector<float> mean(input.rows,0.0f);
        for (size_t r = 0;r<input.rows;r++){
            for (size_t c = 0;c<modelDim;c++){
                mean[r]+=input[r,c]/modelDim;
            }
        }
        invstdevs = std::vector<float>(inRows);
        for (size_t r = 0; r < input.rows; r++) {
            float sumSquared = 0.0f;
            for (size_t c = 0; c < modelDim; c++) {
                float diff = input[r,c] - mean[r];
                sumSquared += diff * diff;
            }
            invstdevs[r] = 1.0f / std::sqrtf(sumSquared / modelDim + eps);
        }
        normalizedMat = Matrix(inRows,modelDim);
        Matrix out(inRows,modelDim);
        for (size_t r = 0;r<input.rows;r++){
            for (size_t c = 0;c<modelDim;c++){
                normalizedMat[r,c] = invstdevs[r]*(input[r,c]-mean[r]);
                out[r,c] = gamma[c]*normalizedMat[r,c]+beta[c];
            }
        }
        return out;
    }
    Matrix backward(Matrix& correct,float eta) override {
        Matrix G(inRows,modelDim);
        for (size_t r = 0;r<inRows;r++){
            for (size_t c = 0;c<modelDim;c++){
                G[r,c] = correct[r,c]*gamma[c];
            }
        }
        std::vector<float> a(inRows);
        std::vector<float> b(inRows);
        for (size_t i = 0;i<inRows;i++){
            float aSum=0;
            float bSum=0;
            for (size_t j = 0;j<modelDim;j++){
                aSum+=G[i,j];
                bSum+=G[i,j]*normalizedMat[i,j];
            }
            a[i]=aSum/modelDim;
            b[i]=bSum/modelDim;
        }
        Matrix dX(inRows,modelDim);
        for (size_t r = 0;r<inRows;r++){
            for (size_t c = 0;c<modelDim;c++){
                dX[r,c]=invstdevs[r]*(G[r,c]-a[r]-normalizedMat[r,c]*b[r]);
            }
        }

        for (size_t j = 0;j<modelDim;j++){
            for (size_t i = 0;i<inRows;i++){
                gamma[j]-=eta*correct[i,j]*normalizedMat[i,j];
                beta[j]-=eta*correct[i,j];
            }
        }

        return dX;
        
    }



};