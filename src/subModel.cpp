#pragma once
#include "mathhelp.cpp"

class subModel{
    public:
    virtual ~subModel() = default;
    virtual Matrix forward(Matrix& input) = 0;
    virtual Matrix backward(Matrix& correct,float eta) = 0;
    virtual float calculateCrossEntropy(size_t correctIndex, const Matrix& predicted) = 0;

};