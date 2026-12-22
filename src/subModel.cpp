#pragma once
#include "mathhelp.cpp"

class subModel{
    public:
    virtual ~subModel() = default;
    virtual Matrix forward(Matrix& input) = 0;
    virtual Matrix backward(Matrix& correct,float eta) = 0;

};