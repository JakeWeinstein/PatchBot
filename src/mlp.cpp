#pragma once
#include "mathhelp.cpp"
#include "mlpLayer.cpp"
#include <vector>
#include <cassert>
#include "subModel.cpp"

class MLP: public subModel{
    private:
    std::vector<mlpLayer> layers;

    public:
    MLP(size_t inDim, size_t projDim, std::mt19937& gen){
        layers.emplace_back(inDim,projDim,ActivationType::gelu,gen);
        layers.emplace_back(projDim,inDim,ActivationType::none,gen);
    }

    void addLayer(mlpLayer& layer){
        layers.push_back(layer);
    }

    Matrix forward(Matrix& input) override{
        for (mlpLayer& layer:layers){
            input = layer.forward(input);
        }
        return input;
    }
    Matrix backward(Matrix& correct,float eta) override{
        for (int i=layers.size()-1;i>=0;i--){
            correct = layers[i].backward(correct,eta);
        }
        return correct;
    }
};