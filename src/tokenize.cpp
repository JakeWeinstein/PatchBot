#pragma once
#include<fstream>
#include<iostream>
#include<vector>
#include<string>
#include<unordered_map>
#include <cctype>
#include<print>
#include "mathhelp.cpp"

//Dedup whole dataset
//Split on spaces or special characters
//Encode in order

class TokenMap{
        
    public:
        std::unordered_map<std::string, size_t> wordToToken;
        std::vector<std::string> tokenToWord;
        size_t tokenctr=0;
        TokenMap() = default;

        void addToken(std::string token){
            if (wordToToken.find(token) == wordToToken.end()){
                wordToToken[token] = tokenctr;
                tokenToWord.push_back(token);
                tokenctr++;
                if (tokenToWord.size()!=tokenctr){
                    std::cerr << "Fucked up token map";
                }
            }
        }
        void fromFile(const std::string& filePath){
            std::ifstream train(filePath);
            if (!train){
                std::cerr << "Train not there, oops\n";
            }
            std::vector<std::string> rawDataSet;
            std::string line;
            while (std::getline(train,line)){
                rawDataSet.push_back(std::move(line));
            }
            for (const auto& dataLine: rawDataSet){
                bool inAWord = false;
                std::string currWord = "";
                for (unsigned char c:dataLine){
                    if (std::isalpha(c)){
                        currWord+=c;
                        inAWord = true;
                    }else{//Non alpha character
                        if (inAWord){
                            inAWord=false;
                            addToken(currWord);
                            currWord = "";
                        }
                        addToken(std::string(1,c));
                    }
                }
                if (inAWord){
                    addToken(currWord);
                }
            }
        }
        std::size_t wordToID(std::string word){
            if (wordToToken.find(word)!= wordToToken.end()){
                return wordToToken[word];
            }
            std::__throw_runtime_error("encoding non-token");
        }
        std::vector<size_t> encode(std::string inStr){
            std::vector<size_t> encodedVec = std::vector<size_t>();
            bool inAWord = false;
            std::string currWord = "";
            for (const char c: inStr){
                if (std::isalpha(c)){
                    currWord+=c;
                    inAWord = true;
                }else{//Non alpha character
                    if (inAWord){
                        inAWord=false;
                        encodedVec.push_back(wordToID(currWord));
                        currWord = "";
                    }
                encodedVec.push_back(wordToID(std::string(1,c)));
                }
            }
            if (inAWord){
                encodedVec.push_back((float)wordToID(currWord));
            }
            return encodedVec;
        }
        std::string decode(std::vector<size_t> tokenIDs){
            std::string outStr="";
            for (size_t ID:tokenIDs){
                outStr.append(tokenToWord[ID]);
            }
            return outStr;
        }
        // std::vector<float> token_to_one_hot(std::string token){
        //     std::vector<float> outvec(tokenctr,0);
        //     outvec[wordToToken[token]]=1;
        //     return outvec;
        // }
};

