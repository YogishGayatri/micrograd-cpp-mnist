#include <iostream>
#include <vector>
#include <cmath>
#include <memory>
#include <functional>
#include <set>
#include <algorithm>
#include "micrograd.hpp"



struct ValueImpl{
    double data;
    double grad;
    std::function<void()> _backward;
    std::vector<Value> _prev;
    std::string _op;

    ValueImpl(double d, std::vector<Value> children, std::string op) : data(d), grad(0.0), _prev(children), _op(op){
        _backward = [](){}; //empty lambda fucntion
    };
};

Value::Value(double data, std::vector<Value> children, std::string op){
    ptr = std::make_shared<ValueImpl>(data, children,op); //this will actually call the struct constructor where everything gets initialized
}

double Value::data() const {
    return ptr->data;
}

double Value::grad() const {
    return ptr->grad;
}
void Value::set_grad(double g){
    ptr->grad = g;
}
std::ostream& operator<<(std::ostream& os, const Value& v){
    os << "Value(data=" << v.data() << ", grad=" << v.grad() <<")";
    return os;
}

Value Value::operator+(const Value& other) const{
    //creation
    Value out(this->data() + other.data(),{*this, other},"+");
     //create a new value z = x + y and the children x, y and the op = "+"
     //this backward function will do nothing initially 
     //once you call z backward it will start


    //backgrad
    out.ptr->_backward = [out, lhs=*this, rhs=other]() mutable {
        lhs.ptr->grad += 1 * out.ptr->grad;
        rhs.ptr->grad += 1 * out.ptr->grad;
    };
    return out;
};

Value Value::operator*(const Value& other) const{
    Value out(this->data() * other.data(), {*this,other},"*");
    
    out.ptr->_backward = [out, lhs=*this, rhs=other]() mutable {
        lhs.ptr->grad += rhs.ptr->data * out.ptr->grad;
        rhs.ptr->grad += lhs.ptr->data * out.ptr->grad;
    };
    return out;
}

Value Value::tanh() const {
    double x = this->data();
    double t = std::tanh(x);
    Value out(t,{*this},"tanh");
    out.ptr->_backward = [out, lhs=*this, t]() mutable {
        lhs.ptr->grad += (1-t*t) * out.ptr->grad;
    };
    return out;
}

Value Value::operator-(const Value& other) const{
    return *this + (other * Value(-1.0));
}

Value Value::pow(double exponent) const{
    double x = this->data();
    Value out(std::pow(x, exponent),{*this},"pow");

    out.ptr->_backward = [out, lhs=*this, exponent, x]() mutable {
        lhs.ptr->grad += exponent * std::pow(x, exponent-1) * out.ptr->grad;
    };
    return out;

}

Value Value::operator/(const Value& other) const {
    return *this * other.pow(-1.0);
}

void Value::backward(){
    std::vector<ValueImpl*> topo;
    std::set<ValueImpl*> visited;

    std::function<void(ValueImpl*)> build_topo = 
    [&](ValueImpl* v){
        if (visited.find(v) == visited.end()){
            visited.insert(v);
            for (auto& child : v->_prev){
                build_topo(child.ptr.get());
            }
            topo.push_back(v);
        }
    };
    build_topo(this->ptr.get());
    this->ptr->grad = 1.0;
    for(auto it = topo.rbegin(); it != topo.rend(); ++it){
        (*it)->_backward(); //it reverses it 
    }

};

void Value::update(double step){
    ptr->data -= step;
}

