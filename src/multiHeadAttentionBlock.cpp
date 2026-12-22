#pragma once
#include "mathhelp.cpp"
#include <vector>
#include <cassert>
#include "subModel.cpp"
#include "attentionBlock.cpp"
#include "mlpLayer.cpp"

class multiHeadAttentionBlock : public subModel{
    private:
    
    mlpLayer linearProj;
    size_t modelDim;
    size_t attentionDim;
    size_t inRows;
    std::vector<attentionBlock> attentionblocks;

    public:
    multiHeadAttentionBlock(size_t attentionDim, size_t modelDim, size_t attentionHeadCt, std::mt19937& gen):
    linearProj(modelDim,modelDim,ActivationType::none,gen),
    modelDim(modelDim),
    attentionDim(attentionDim)
    {
        assert(attentionDim*attentionHeadCt==modelDim);
        attentionblocks.reserve(attentionHeadCt);
        for (size_t i = 0;i<attentionHeadCt;i++){
            attentionblocks.emplace_back(attentionDim,modelDim,gen);
        }
    }

    Matrix forward(Matrix& input) override{
        inRows=input.rows;
        Matrix out(input.rows,input.cols);
        for (size_t i=0;i<attentionblocks.size();i++){
            Matrix blockOut = attentionblocks[i].forward(input);
            for (size_t r = 0;r<input.rows;r++){
                for (size_t c = 0;c<attentionDim;c++){
                    out[r,i*attentionDim+c]=blockOut[r,c];
                }
            }
        }
        return linearProj.forward(out);
    }
    Matrix backward(Matrix& correct,float eta) override{
        correct = linearProj.backward(correct,eta);
        Matrix dX(inRows,modelDim);
        for (size_t i=0;i<attentionblocks.size();i++){
            Matrix blockGrad(inRows,attentionDim);
            for (size_t r = 0;r<inRows;r++){
                for (size_t c = 0;c<attentionDim;c++){
                    blockGrad[r,c]=correct[r,i*attentionDim+c];
                }
            }

            Matrix blockdX = attentionblocks[i].backward(blockGrad,eta);
            for (size_t i = 0;i<dX.mat.size();i++){
                dX.mat[i]+=blockdX.mat[i];
            }
        }
        return dX;
    }


};