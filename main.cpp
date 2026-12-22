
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
    const size_t FFN_projDim = 400;
    const size_t maxContextLen = 1024;
    const size_t attentionDim = 25;
    const size_t attentionHeadCt = 4;
    const size_t transformerBlockCt = 3;
    const float eta = 0.1f;
    const long int seed = 0;
    std::mt19937 gen(seed);

    const size_t correctIdx=15;
    std::vector<size_t> input = tmap.encode("this is buffed");
    std::println("{}",input);
    std::cout << tmap.decode(input) <<std::endl;

    Matrix correct(1,vocabsize);
    correct.mat[correctIdx]=1;

    Model model = Model(vocabsize,modelDim,maxContextLen,attentionDim,attentionHeadCt,FFN_projDim,transformerBlockCt,gen);

    size_t iters=0;
    size_t maxIters=100;
    float loss = INFINITY;
    Matrix out;
    while (loss > 0.001f && iters < maxIters){

        out = model.forward(input);
        model.backward(correct,eta);
        loss = model.calculateLoss(correctIdx,out);
        std::cout << loss << std::endl;
        iters++;
    }
    auto it = std::max_element(out.mat.begin(), out.mat.end());
    int index = std::distance(out.mat.begin(), it);
    std::println("{}",index);


}

