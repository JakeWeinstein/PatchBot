#pragma once
#include <type_traits>
#include <cassert>
#include "subModel.cpp"
#include "mathhelp.cpp"

class embeddingBlock{
    private:
    // size_t vocabSize;
    size_t modelDim;
    Matrix embeddings;
    Matrix positionalEmbeddings;
    std::vector<size_t> input;

    public:
    embeddingBlock(size_t vocabSize, size_t modelDim, size_t maxContextLen, std::mt19937& gen):
    // vocabSize(vocabSize),
    modelDim(modelDim),
    embeddings(vocabSize,modelDim,gen),
    positionalEmbeddings(maxContextLen,modelDim,gen){}
    Matrix forward(std::vector<size_t>& input){
        this->input = input;
        Matrix out(input.size(),modelDim);
        for (size_t i = 0;i<input.size();i++){
            size_t ID = input[i];
            std::copy(embeddings.mat.begin()+modelDim*ID,embeddings.mat.begin()+modelDim*ID+modelDim,out.mat.begin()+i*modelDim);
            for (size_t j=0;j<modelDim;j++){
                out[i,j]+=positionalEmbeddings[i,j];
            }
        }
        return out;
    }

    Matrix backward(Matrix& correct,float eta){
        assert(correct.cols==embeddings.cols);
        for (size_t xrowIdx=0;xrowIdx<correct.rows;xrowIdx++){
            size_t embRow=input[xrowIdx];
            for (size_t xcolIdx=0;xcolIdx<correct.cols;xcolIdx++){
                embeddings[embRow,xcolIdx]-=eta*correct[xrowIdx,xcolIdx];
                positionalEmbeddings[xrowIdx,xcolIdx]-=eta*correct[xrowIdx,xcolIdx];
            }
        }
        return correct;
    }

};