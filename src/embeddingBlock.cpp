#pragma once
#include <type_traits>
#include "subModel.cpp"
#include "mathhelp.cpp"

class embeddingBlock : public subModel{
    private:
    // size_t vocabSize;
    size_t modelDim;
    Matrix embeddings;

    public:
    embeddingBlock(size_t vocabSize, size_t modelDim, std::mt19937& gen):
    // vocabSize(vocabSize),
    modelDim(modelDim),
    embeddings(vocabSize,modelDim,gen){}
    Matrix forward(Matrix& input) override{
        Matrix out(input.mat.size(),modelDim);
        for (size_t i = 0;i<input.mat.size();i++){
            size_t ID = (size_t)(input.mat[i]);
            std::copy(embeddings.mat.begin()+modelDim*ID,embeddings.mat.begin()+modelDim*ID+modelDim,out.mat.begin()+i*modelDim);
        }
        return out;
    }

    Matrix backward(Matrix& correct,float eta) override{
        for (size_t i=0;i<embeddings.mat.size();i++){
            embeddings.mat[i]-=eta*correct.mat[i];
        }
        return correct;
    }
    float calculateCrossEntropy(size_t correctIndex, const Matrix& predicted) override{
        std::__throw_runtime_error("calculating loss from embedding block");
    }


};