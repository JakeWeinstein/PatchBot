#pragma once
#include "mathhelp.cpp"
#include <vector>
#include "subModel.cpp"
#include "mlp.cpp"
#include "multiHeadAttentionBlock.cpp"
#include "layerNorm.cpp"

class transformerBlock : public subModel {
    private:
    layerNorm layernorm1;
    multiHeadAttentionBlock multihead;
    layerNorm layernorm2;
    MLP mlp;
    size_t inRows;

    public:
    transformerBlock(size_t modelDim, size_t attentionDim, size_t attentionHeadCt, size_t mlpProjDim, std::mt19937& gen):
    layernorm1(modelDim),
    multihead(attentionDim,modelDim,attentionHeadCt,gen),
    layernorm2(modelDim),
    mlp(modelDim,mlpProjDim,gen)
    {}
    Matrix forward(Matrix& input) override {
        inRows = input.rows;
        Matrix X = input;
        input = layernorm1.forward(input);
        input = multihead.forward(input);
        X+=input;
        input = X;
        input = layernorm2.forward(input);
        input = mlp.forward(input);
        input +=X;
        return input;

    }
    Matrix backward(Matrix& correct,float eta) override {
        Matrix dU = correct;
        correct = mlp.backward(correct,eta);
        correct = layernorm2.backward(correct,eta);
        correct += dU;
        dU = correct;
        correct = multihead.backward(correct,eta);
        correct = layernorm1.backward(correct,eta);
        correct += dU;
        return correct;
    }

};