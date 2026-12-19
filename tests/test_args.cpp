#include <cmath>
#include <vector>

#include "args.hpp"
#include "check.hpp"

int main() {
  char p0[] = "prog", p1[] = "--models", p2[] = "4", p3[] = "--hidden", p4[] = "256,128",
       p5[] = "--lr", p6[] = "0.05";
  char* valid_argv[] = {p0, p1, p2, p3, p4, p5, p6};
  Args valid(7, valid_argv);
  valid.reject_unknown({"models", "hidden", "lr"});
  CHECK(valid.get_int("models", 0) == 4);
  CHECK(valid.get_int_list("hidden", "") == std::vector<int>({256, 128}));
  CHECK(std::fabs(valid.get_float("lr", 0.0f) - 0.05f) < 1e-6f);

  char n0[] = "prog", n1[] = "--models", n2[] = "4x";
  char* number_argv[] = {n0, n1, n2};
  Args bad_number(3, number_argv);
  bool number_thrown = false;
  try {
    (void)bad_number.get_int("models", 0);
  } catch (const std::invalid_argument&) {
    number_thrown = true;
  }
  CHECK(number_thrown);

  char u0[] = "prog", u1[] = "--model", u2[] = "4";
  char* unknown_argv[] = {u0, u1, u2};
  Args unknown(3, unknown_argv);
  bool unknown_thrown = false;
  try {
    unknown.reject_unknown({"models"});
  } catch (const std::invalid_argument&) {
    unknown_thrown = true;
  }
  CHECK(unknown_thrown);

  char l0[] = "prog", l1[] = "--hidden", l2[] = "256,x";
  char* list_argv[] = {l0, l1, l2};
  Args bad_list(3, list_argv);
  bool list_thrown = false;
  try {
    (void)bad_list.get_int_list("hidden", "256");
  } catch (const std::invalid_argument&) {
    list_thrown = true;
  }
  CHECK(list_thrown);

  return finish_tests("test_args");
}
