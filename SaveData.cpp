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
    const std::string prefix = "SaveData-";
    const std::string prefix2 = "ResultData-";
    bool has_latest = false;
    std::filesystem::file_time_type latest_time;
    std::filesystem::path latest_path;

    std::error_code dir_ec;
    for (auto& entry : std::filesystem::directory_iterator("./SavedData/", dir_ec)) {
        if (dir_ec) break;
        if (!entry.is_regular_file()) continue;

        std::string filename = entry.path().filename().string();
        if (!prefix.empty() && filename.rfind(prefix, 0) != 0) continue;

        std::error_code time_ec;
        auto current_time = entry.last_write_time(time_ec);
        if (time_ec) continue;

        if (!has_latest || current_time > latest_time) {
            has_latest = true;
            latest_time = current_time;
            latest_path = entry.path();
        }
    }
    std::ifstream file(latest_path);

    has_latest = false;
    std::filesystem::file_time_type latest_time2;
    std::filesystem::path latest_path2;
    for (auto& entry : std::filesystem::directory_iterator("./SavedData/", dir_ec)) {
        if (dir_ec) break;
        if (!entry.is_regular_file()) continue;

        std::string filename = entry.path().filename().string();
        if (!prefix2.empty() && filename.rfind(prefix2, 0) != 0) continue;

        std::error_code time_ec;
        auto current_time = entry.last_write_time(time_ec);
        if (time_ec) continue;

        if (!has_latest || current_time > latest_time2) {
            has_latest = true;
            latest_time2 = current_time;
            latest_path2 = entry.path();
        }
    }
    std::ifstream file2(latest_path2);
    
    std::string line;

    file2 >> line >> line;
    this->actualAges = std::stoi(line);
    this->TotalAges = std::stoi(line);

    file >> line >> line;
    this->_nbr_image = std::stoi(line);
    file >> line >> line;
    this->_nbr_neuralsOnHidden = std::stoi(line);
    file >> line >> line;
    this->_nbr_hidden = std::stoi(line);
    file >> line >> line;
    this->_nbr_neuralsOnInput = std::stoi(line);

    int totallayer = this->_nbr_hidden + 1;
    this->_layer.resize(static_cast<size_t>(totallayer));

    for (int i = 0; i < totallayer; ++i) {
        int neuralsCount = 0;
        int weightsPerNeural = 0;

        if (i < this->_nbr_hidden) {
            neuralsCount = this->_nbr_neuralsOnHidden;
            weightsPerNeural = (i < this->_nbr_hidden - 1) ? this->_nbr_neuralsOnHidden : this->_nbr_image;
        }
        else {
            neuralsCount = this->_nbr_image;
            weightsPerNeural = 0;
        }

        this->_layer[i].neurals.resize(neuralsCount);

        for (int j = 0; j < neuralsCount; ++j) {
            this->_layer[i].neurals[j].weights.resize(weightsPerNeural);
            for (int k = 0; k < weightsPerNeural; ++k) {
                if (!(file >> line)) {
                    std::cerr << "error weights " << i << " neurals " << j << std::endl;
                    return;
                }
                this->_layer[i].neurals[j].weights[k] = std::stod(line);
            }
            if (!(file >> line)) {
                std::cerr << "error bias " << i << " neurals " << j << std::endl;
                return;
            }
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
    this->resultfile << "age " << this->TotalAges << std::endl;
}

void SaveData::printData(Layer& layer)
{
    
    if (!this->savefile.is_open() || this->file_exist) {
        this->file_exist = false;
        this->savefile.close();
        this->resultfile.close();
        this->createFile();
        this->printParams(this->_nbr_image, this->_nbr_neuralsOnHidden, this->_nbr_hidden, this->_nbr_neuralsOnInput);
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
    if (this->file_exist) {
        this->file_exist = false;
        this->savefile.close();
        this->resultfile.close();
        this->createFile();
        this->printParams(this->_nbr_image, this->_nbr_neuralsOnHidden, this->_nbr_hidden, this->_nbr_neuralsOnInput);
    }
    double pourcent = (static_cast<double>(correct) / static_cast<double>(total)) * 100.0;
    this->resultfile << "Actual Age : " << age << " -     Actual Score :" << correct << "/" << total << std::endl << " Actual Best Score: " << best << "/" << total 
        << "  -    Pourcentage : " << std::fixed << std::setprecision(2) << pourcent << "/100%" << std::endl << std::endl;
}

void SaveData::AddAge(int ages) {
    this->TotalAges += ages;
}