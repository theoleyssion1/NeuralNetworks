#include "SaveData.h"

#include <chrono>
#include <format>

SaveData::SaveData()
{
    if (std::filesystem::is_empty("./SavedData/")) {
        this->file_exist = false;
    }
    else {
        this->file_exist = true;
    }
}

SaveData::~SaveData()
{
    if (this->savefile.is_open()) {
        this->savefile.close();
        std::cout << "File Data Saved" << std::endl;
    }
    if (this->resultfile.is_open()) {
        this->resultfile.close();
        std::cout << "File Result Saved" << std::endl;
    }
}

void SaveData::createFile()
{
    auto now = std::chrono::system_clock::now();
    auto local_time = std::chrono::current_zone()->to_local(now);

    auto second = std::chrono::floor<std::chrono::seconds>(local_time);
    std::string time = std::format("{:%d-%m-%Y_%H-%M-%S}", second);

    this->savefile.open("./SavedData/SaveData-" + time + ".txt");
    if (!this->savefile.is_open())
        std::cerr << "SaveFile can't be create. " << std::endl;

    this->resultfile.open("./SavedData/ResultData-" + time + ".txt");
    if (!this->resultfile.is_open())
        std::cerr << "ResultFile can't be create. " << std::endl;
}

void SaveData::ReceiveData()
{
    std::string prefix = "SaveData-";
    bool has_latest = false;
    std::filesystem::file_time_type latest_time;
    std::filesystem::path latest_path;
    for (const auto& entry : std::filesystem::directory_iterator("./SavedData/")) {
        if (!entry.is_regular_file()) {
            continue;
        }

        const std::string filename = entry.path().filename().string();
        if (!prefix.empty() && filename.rfind(prefix, 0) != 0) {
            continue;
        }

        std::error_code ec;
        const auto current_time = entry.last_write_time(ec);
        if (ec) {
            continue;
        }

        if (!has_latest || current_time > latest_time) {
            has_latest = true;
            latest_time = current_time;
            latest_path = entry.path();
        }
    }

    std::string line;
    std::ifstream file(latest_path.string());

    file >> line;
    file >> line;
    this->_nbr_image = std::stoi(line);
    file >> line;
    file >> line;
    this->_nbr_neuralsOnHidden = std::stoi(line);
    file >> line;
    file >> line;
    this->_nbr_hidden = std::stoi(line);
    file >> line;
    file >> line;
    this->_nbr_neuralsOnInput = std::stoi(line);
    const size_t expectedWeights = static_cast<size_t>(this->_nbr_neuralsOnHidden) * static_cast<size_t>(this->_nbr_hidden);

    std::cout << "nbr_image: " << this->_nbr_image << " nbr_neuralsOnHidden : " << this->_nbr_neuralsOnHidden <<  " nbr_hidden : "<< this->_nbr_hidden << " nbr_neuralsOnInput : "<< this->_nbr_neuralsOnInput << std::endl;
    int totallayer = this->_nbr_hidden + 1;
    this->_layer.resize(totallayer);
    for (int i = 0; i < totallayer; i++) {
        if (i == totallayer - 1) {
            this->_layer[i].neurals.resize(this->_nbr_image);
        }
        else {
            this->_layer[i].neurals.resize(this->_nbr_neuralsOnHidden);
        }

        for (int j = 0; j < this->_layer[i].neurals.size(); j++) {
            if (i == 0) {
                this->_layer[i].neurals[j].weights.resize(this->_nbr_neuralsOnInput * this->_nbr_neuralsOnHidden);
            }
            else if (i <= this->_nbr_hidden - 1) {
                this->_layer[i].neurals[j].weights.resize(this->_nbr_neuralsOnHidden * this->_nbr_neuralsOnHidden);
            }
            else {
                this->_layer[i].neurals[j].weights.resize(this->_nbr_neuralsOnHidden * this->_nbr_image);
            }
            for (int k = 0; k < this->_layer[i].neurals[j].weights.size(); k++) {
                
                file >> line;
                this->_layer[i].neurals[j].weights[k] = std::stod(line);
            }
            file >> line;
            this->_layer[i].neurals[j].bias = std::stod(line);

        }
    }
}


void SaveData::printParams(int nbr_image, int nbr_neuralsOnHidden, int nbr_hidden, int nbr_neuralsOnInput)
{
    this->savefile << "nbr_image " << nbr_image << std::endl;
    this->savefile << "nbr_neuralsOnHidden " << nbr_neuralsOnHidden << std::endl;
    this->savefile << "nbr_hidden " << nbr_hidden << std::endl;
    this->savefile << "nbr_neuralsOnInput " << nbr_neuralsOnInput << std::endl;
}

void SaveData::printData(Layer& layer)
{
    
    if (this->savefile.is_open()) {
        auto now = std::chrono::system_clock::now();
        auto local_time = std::chrono::current_zone()->to_local(now);

        auto second = std::chrono::floor<std::chrono::seconds>(local_time);
        std::string time = std::format("{:%d-%m-%Y_%H-%M-%S}", second);

        this->savefile.open("./SavedData/SaveData-" + time + ".txt");
        if (!this->savefile.is_open())
            std::cerr << "SaveFile can't be create. " << std::endl;
    }
    for (int i = 0; i < layer.neurals.size(); i++) {
        for (int j = 0; j < layer.neurals[i].weights.size(); j++) {
            this->savefile << layer.neurals[i].weights[j] << std::endl;
        }
        this->savefile << layer.neurals[i].bias << std::endl;
    }
}

void SaveData::printResult(int age, int correct, int total, int best)
{
    this->resultfile << "Actual Age : " << age << " - Actual Score :" << correct << "/" << total << std::endl << " Actual Best Score: " << best << "/" << total << std::endl << std::endl;
}