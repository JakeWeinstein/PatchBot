#pragma once
#include <vector>
#include "subModel.cpp"
#include "outputBlock.cpp"

#include <memory>


class Model{

    private:
    std::vector<std::unique_ptr<subModel>> blocks;

    public:
    Model() = default;
    Matrix forward(Matrix input){
        for (auto& block:blocks){
            input = block->forward(input);
        }
        return input;
    }
    Matrix backward(Matrix correct,float eta){
        for (int i=blocks.size()-1;i>=0;i--){
            correct = blocks[i]->backward(correct,eta);
        }
        return correct;
    }
    void addBlock(std::unique_ptr<subModel> model){
        blocks.push_back(std::move(model));
    }
    float calculateLoss(size_t correctIndex, const Matrix& predicted){
        return blocks.back()->calculateCrossEntropy(correctIndex,predicted);
    }

};