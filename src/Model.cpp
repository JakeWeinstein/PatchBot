#pragma once
#include <vector>
#include "subModel.cpp"
#include "outputBlock.cpp"
#include "embeddingBlock.cpp"
#include "transformerBlock.cpp"
#include "layerNorm.cpp"
#include <memory>

class Model{

    private:
    embeddingBlock embeddingblock;
    layerNorm finalnorm;
    outputBlock outputblock;
    std::vector<transformerBlock> blocks;

    public:
    Model(size_t vocabSize, size_t modelDim,size_t maxContextLen,size_t attentionDim, size_t attentionHeadCt,size_t mlpProjDim, size_t transformerBlockCt, std::mt19937& gen):
    embeddingblock(vocabSize,modelDim,maxContextLen,gen),
    finalnorm(modelDim),
    outputblock(modelDim,vocabSize,gen)
    {
        blocks.reserve(transformerBlockCt);
        for (size_t i = 0; i<transformerBlockCt;i++){
            blocks.emplace_back(modelDim,attentionDim,attentionHeadCt,mlpProjDim,gen);
        }
    }
    Matrix forward(std::vector<size_t>& tokenVec){
        Matrix out = embeddingblock.forward(tokenVec);
        for (auto& block:blocks){
            out = block.forward(out);
        }
        out = finalnorm.forward(out);
        out = outputblock.forward(out);
        return out;
    }
    Matrix backward(Matrix correct,float eta){
        correct = outputblock.backward(correct,eta);
        correct = finalnorm.backward(correct,eta);
        for (int i=blocks.size()-1;i>=0;i--){
            correct = blocks[i].backward(correct,eta);
        }
        correct = embeddingblock.backward(correct,eta);
        return correct;
    }
    float calculateLoss(size_t correctIndex, const Matrix& predicted){
        return outputblock.calculateCrossEntropy(correctIndex,predicted);
    }

};