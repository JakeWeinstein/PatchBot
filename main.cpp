
#include <string>
#include <print>
#include <vector>
#include "src/tokenize.cpp"
#include "src/mlp.cpp"
#include <iostream>
#include <random>

int main(){
    std::string trainPath = "dataset/train.txt";
    TokenMap tmap{};
    tmap.fromFile(trainPath);
    const size_t modelDim = 100;
    const float eta = 0.1f;
    const long int seed = 0;
    std::mt19937 gen(seed);

    const size_t correctIdx=10;
    Matrix testIn(1,modelDim,gen);
    Matrix correct(1,modelDim);
    correct.mat[correctIdx]=1;

    MLP network = MLP();
    mlpLayer layer1(modelDim,modelDim,ActivationType::gelu,gen);
    network.addLayer(layer1);
    mlpLayer layer2(modelDim,modelDim,ActivationType::softmax,gen);
    network.addLayer(layer2);

    size_t iters=0;
    size_t maxIters=10;
    float loss = INFINITY;
    Matrix out;
    while (loss > 0.1f && iters < maxIters){

        out = network.forward(testIn);
        network.backward(correct,eta);
        loss = network.calculateCrossEntropy(correctIdx,out);
        std::cout << loss << std::endl;
        iters++;
    }
    std::println("{}",out.mat);


}

