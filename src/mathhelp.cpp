#pragma once
#include <vector>
#include <random>
#include <cassert>
#include <algorithm>

class Matrix{
    public:
    size_t rows=0;
    size_t cols=0;
    std::vector<float> mat;
    Matrix()=default;
    Matrix(size_t rows, size_t cols){
        this->rows = rows;
        this->cols = cols;
        mat = std::vector<float>(rows*cols,0);
    }
    Matrix(size_t rows, size_t cols,std::mt19937& gen):
    rows(rows),
    cols(cols)
    {
        mat = std::vector<float>(rows*cols);
        std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f/float(rows)));
        std::generate(mat.begin(),mat.end(),[&]() { return dist(gen); });
    }
    const float& operator[](size_t r, size_t c) const{
        return mat[cols*r+c];
    }
    float& operator[](size_t r, size_t c){
        return mat[cols*r+c];
    }
    void inPlaceRowWiseSoftMax(){
        for (size_t r = 0;r<rows;r++){
            float expsum = 0;
            const auto maxel = std::max_element(mat.begin()+cols*r,mat.begin()+cols*r+cols);
            const float maxval = *maxel;
            for (size_t c=0;c<cols;c++){
                operator[](r,c) = std::exp(operator[](r,c)-maxval);
                expsum+=operator[](r,c);
            }
            for (size_t c=0;c<cols;c++){
                operator[](r,c)/=expsum;
            }
        }
    }
    Matrix& operator+=(const Matrix& rhs){
        assert(rows==rhs.rows && cols ==rhs.cols);
        for (size_t r = 0;r<rows;r++){
            for (size_t c = 0;c<cols;c++){
                operator[](r,c) += rhs[r,c];
            }
        }
        return *this;
    }
    
    Matrix(std::vector<float> mat):
    rows(1),
    cols(mat.size()),
    mat(mat){}
};


class Vec{
    public:
    std::vector<float> vecData;
    Vec(size_t initLen){
        vecData=std::vector<float>(initLen);
    }
    Vec(size_t initLen,std::mt19937& gen){
        vecData=std::vector<float>(initLen);
        std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f/float(initLen)));
        std::generate(vecData.begin(),vecData.end(),[&]() { return dist(gen); });
    }
};