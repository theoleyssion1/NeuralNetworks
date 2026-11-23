#pragma once
#include <vector>

struct Neural {
	bool print;
	std::vector<Neural> previewNeural;
	std::vector<Neural> nextNeural;
};

struct Layer {
	std::vector<Neural> neurals;
};