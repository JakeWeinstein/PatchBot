
#include <string>
#include <print>
#include <vector>
#include "src/tokenize.cpp"
#include "src/Model.cpp"
#include "src/mlp.cpp"
#include "src/embeddingBlock.cpp"
#include <iostream>
#include <random>

int main(){
    std::string trainPath = "dataset/train.txt";
    TokenMap tmap{};
    tmap.fromFile(trainPath);

    size_t vocabsize = tmap.tokenctr;
    const size_t modelDim = 100;
    const float eta = 0.1f;
    const long int seed = 0;
    std::mt19937 gen(seed);

    const size_t correctIdx=10;
    Matrix input = tmap.encode("this is buffed");
    std::println("{}",input.mat);
    std::cout << tmap.decode(input) <<std::endl;

    Matrix correct(1,modelDim);
    correct.mat[correctIdx]=1;

    std::unique_ptr<MLP> mlp = std::make_unique<MLP>();
    mlpLayer layer1(modelDim,modelDim,ActivationType::gelu,gen);
    mlp->addLayer(layer1);
    std::unique_ptr<outputBlock> outBlock = std::make_unique<outputBlock>(modelDim,modelDim,gen);

    std::unique_ptr<embeddingBlock> embBlock = std::make_unique<embeddingBlock>(vocabsize,modelDim,gen);

    Model model = Model();
    model.addBlock(std::move(embBlock));
    model.addBlock(std::move(mlp));
    model.addBlock(std::move(outBlock));

    size_t iters=0;
    size_t maxIters=10;
    float loss = INFINITY;
    Matrix out;
    while (loss > 0.1f && iters < maxIters){

        out = model.forward(input);
        model.backward(correct,eta);
        loss = model.calculateLoss(correctIdx,out);
        std::cout << loss << std::endl;
        iters++;
    }
    std::println("{}",out.mat);


}

