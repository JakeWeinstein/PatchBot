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
    MLP() = default;

    void addLayer(mlpLayer& layer){
        layers.push_back(layer);
    }

    Matrix forward(Matrix input){
        for (mlpLayer& layer:layers){
            input = layer.forward(input);
        }
        return input;
    }
    Matrix backward(Matrix correct,float eta){
        for (int i=layers.size()-1;i>=0;i--){
            correct = layers[i].backward(correct,eta);
        }
        return correct;
    }
    float calculateCrossEntropy(size_t correctIndex, const Matrix& predicted){
        return -std::logf(predicted.mat[(predicted.rows-1)*predicted.cols + correctIndex]);
    }
};