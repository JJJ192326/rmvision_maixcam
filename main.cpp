
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

#include <opencv2/opencv.hpp>

#include "maix_camera.hpp"
#include "maix_display.hpp"
#include "maix_err.hpp"
#include "maix_image.hpp"
#include "maix_image_cv.hpp"
#include "maix_uart.hpp"

using namespace cv;
using namespace std;

namespace {

constexpr int kGrid = 8;
constexpr int kWarp = 800;
constexpr int kCell = kWarp / kGrid;

const int kDigit1[kGrid][kGrid] = {
    {0, 0, 0, 1, 1, 0, 0, 0}, {0, 0, 1, 1, 1, 0, 0, 0}, {0, 0, 0, 1, 1, 0, 0, 0},
    {0, 0, 0, 1, 1, 0, 0, 0}, {0, 0, 0, 1, 1, 0, 0, 0}, {0, 0, 0, 1, 1, 0, 0, 0},
    {0, 1, 1, 1, 1, 1, 1, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
};
const int kDigit2[kGrid][kGrid] = {
    {0, 0, 1, 1, 1, 1, 0, 0}, {0, 1, 1, 0, 0, 1, 1, 0}, {0, 0, 0, 0, 0, 1, 1, 0},
    {0, 0, 0, 0, 1, 1, 0, 0}, {0, 0, 0, 1, 1, 0, 0, 0}, {0, 0, 1, 1, 0, 0, 0, 0},
    {0, 1, 1, 1, 1, 1, 1, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
};
const int kDigit3[kGrid][kGrid] = {
    {0, 0, 1, 1, 1, 1, 0, 0}, {0, 1, 1, 0, 0, 1, 1, 0}, {0, 0, 0, 0, 0, 1, 1, 0},
    {0, 0, 0, 1, 1, 1, 0, 0}, {0, 0, 0, 0, 0, 1, 1, 0}, {0, 1, 1, 0, 0, 1, 1, 0},
    {0, 0, 1, 1, 1, 1, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
};

enum LightColor { kLightNone = 0, kLightRed = 1, kLightGreen = 2, kLightYellow = 3 };

struct Detection {
  bool ok{false};
  int source{0};
  bool lit[kGrid][kGrid] = {};
  int lit_cells{0};
  int digit{0};
  int score{0};
  int margin{0};
  int light{kLightNone};
};

struct Quad {
  bool ok{false};
  vector<Point2f> pts;
  int source{0};
};

vector<Point2f> orderPoints(const vector<Point2f>& pts) {
  vector<Point2f> rect(4);
  vector<float> sum(4), diff(4);
  for (int i = 0; i < 4; i++) {
    sum[i] = pts[i].x + pts[i].y;
    diff[i] = pts[i].x - pts[i].y;
  }
  rect[0] = pts[min_element(sum.begin(), sum.end()) - sum.begin()];
  rect[2] = pts[max_element(sum.begin(), sum.end()) - sum.begin()];
  rect[1] = pts[max_element(diff.begin(), diff.end()) - diff.begin()];
  rect[3] = pts[min_element(diff.begin(), diff.end()) - diff.begin()];
  return rect;
}

Quad locateRedPcb(const Mat& bgr) {
  Quad quad;
  Mat hsv, m1, m2, mask;
  cvtColor(bgr, hsv, COLOR_BGR2HSV);
  inRange(hsv, Scalar(0, 90, 50), Scalar(16, 255, 205), m1);
  inRange(hsv, Scalar(164, 90, 50), Scalar(180, 255, 205), m2);
  bitwise_or(m1, m2, mask);
  morphologyEx(mask, mask, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(9, 9)));

  vector<vector<Point>> contours;
  findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
  const double image_area = static_cast<double>(bgr.cols) * bgr.rows;

  double best = 0;
  RotatedRect best_rect;
  for (const auto& c : contours) {
    const double a = contourArea(c);
    if (a > best) {
      best = a;
      best_rect = minAreaRect(c);
    }
  }
  if (best < image_area * 0.08) return quad;

  const double long_side = std::max(best_rect.size.width, best_rect.size.height);
  const double short_side = std::min(best_rect.size.width, best_rect.size.height);
  if (short_side <= 1.0) return quad;
  if (long_side / short_side > 1.35) return quad;
  if (best / (long_side * short_side) < 0.80) return quad;

  const double shrink = 0.03;
  const Point2f center = best_rect.center;
  const float angle = static_cast<float>(best_rect.angle * CV_PI / 180.0);
  const Point2f u(std::cos(angle), std::sin(angle));
  const Point2f v(-std::sin(angle), std::cos(angle));
  const float hu = static_cast<float>(long_side * 0.5 * (1.0 - shrink));
  const float hv = static_cast<float>(short_side * 0.5 * (1.0 - shrink));
  if (hu < 1.0f || hv < 1.0f) return quad;

  quad.pts = {center - u * hu - v * hv, center + u * hu - v * hv,
              center + u * hu + v * hv, center - u * hu + v * hv};
  quad.ok = true;
  quad.source = 1;
  return quad;
}

Quad locateLedLattice(const Mat& bgr) {
  Quad quad;
  Mat gray, blur, mask;
  cvtColor(bgr, gray, COLOR_BGR2GRAY);
  GaussianBlur(gray, blur, Size(5, 5), 0);

  const int block = std::max(61, (bgr.cols / 8) | 1);
  adaptiveThreshold(blur, mask, 255, ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY, block, -10);
  morphologyEx(mask, mask, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(7, 7)));
  morphologyEx(mask, mask, MORPH_OPEN, getStructuringElement(MORPH_RECT, Size(3, 3)));

  vector<vector<Point>> contours;
  findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
  const double image_area = static_cast<double>(bgr.cols) * bgr.rows;

  struct Blob {
    Point2f center;
    double side;
  };
  vector<Blob> blobs;
  for (const auto& c : contours) {
    const double area = contourArea(c);
    if (area < 20.0 || area > image_area * 0.02) continue;
    const RotatedRect box = minAreaRect(c);
    if (box.size.width < 2 || box.size.height < 2) continue;
    const float ls = std::max(box.size.width, box.size.height);
    const float ss = std::min(box.size.width, box.size.height);
    if (ls / ss > 1.8f) continue;
    if (area / (ls * ss) < 0.55) continue;
    blobs.push_back({box.center, std::sqrt(area)});
  }
  if (blobs.size() < 16) return quad;

  double mode_side = 0.0;
  int mode_count = 0;
  for (const auto& b : blobs) {
    int count = 0;
    for (const auto& o : blobs) {
      if (std::fabs(o.side - b.side) <= 0.2 * b.side) ++count;
    }
    if (count > mode_count) {
      mode_count = count;
      mode_side = b.side;
    }
  }
  if (mode_side <= 0.0) return quad;

  vector<Point2f> centers;
  for (const auto& b : blobs) {
    if (std::fabs(b.side - mode_side) <= 0.35 * mode_side) centers.push_back(b.center);
  }
  if (centers.size() < 16) return quad;

  const RotatedRect rect = minAreaRect(centers);
  const double pitch = std::min(rect.size.width, rect.size.height) / 7.0;
  if (pitch <= 1.0) return quad;

  Point2f center = rect.center;
  {
    Point2f sum(0, 0);
    int count = 0;
    for (const auto& p : centers) {
      if (norm(p - center) < pitch * 5.0) {
        sum += p;
        ++count;
      }
    }
    if (count > 0) center = sum / static_cast<float>(count);
  }

  const float angle = static_cast<float>(rect.angle * CV_PI / 180.0);
  const Point2f u(std::cos(angle), std::sin(angle));
  const Point2f v(-std::sin(angle), std::cos(angle));
  const float half = static_cast<float>(pitch * 4.0);

  quad.pts = {center - u * half - v * half, center + u * half - v * half,
              center + u * half + v * half, center - u * half + v * half};
  quad.ok = true;
  quad.source = 2;
  return quad;
}

void sampleGrid(const Mat& warp, Detection& det) {
  Mat hsv;
  cvtColor(warp, hsv, COLOR_BGR2HSV);
  const int margin = 12;
  for (int r = 0; r < kGrid; r++) {
    for (int c = 0; c < kGrid; c++) {
      const Rect cell(c * kCell + margin, r * kCell + margin, kCell - 2 * margin,
                      kCell - 2 * margin);
      Mat cell_hsv = hsv(cell);
      Mat lit_mask;
      inRange(cell_hsv, Scalar(0, 140, 150), Scalar(180, 255, 255), lit_mask);
      const double area = static_cast<double>(cell.width) * cell.height;
      det.lit[r][c] = countNonZero(lit_mask) / area > 0.22;
      if (det.lit[r][c]) det.lit_cells++;
    }
  }
}

void matchDigit(Detection& det) {
  const int (*templates[3])[kGrid] = {kDigit1, kDigit2, kDigit3};
  double best_pct = -1.0;
  double second_pct = -1.0;
  int best_digit = 0;

  for (int d = 0; d < 3; d++) {
    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        int score = 0;
        int maximum = 0;
        for (int r = 0; r < kGrid; r++) {
          for (int c = 0; c < kGrid; c++) {
            const int rr = r + dy;
            const int cc = c + dx;
            const int expected =
                (rr >= 0 && rr < kGrid && cc >= 0 && cc < kGrid) ? templates[d][rr][cc] : 0;
            const int weight = expected ? 3 : 1;
            maximum += weight;
            if (static_cast<int>(det.lit[r][c]) == expected) score += weight;
          }
        }
        const double pct = maximum > 0 ? 100.0 * score / maximum : 0.0;
        if (pct > best_pct) {
          second_pct = best_pct;
          best_pct = pct;
          best_digit = d + 1;
        } else if (pct > second_pct) {
          second_pct = pct;
        }
      }
    }
  }

  det.score = static_cast<int>(std::lround(best_pct));
  det.margin = static_cast<int>(std::lround(best_pct - second_pct));
  if (best_pct >= 82.0 && (best_pct - second_pct) >= 6.0) det.digit = best_digit;
}

void classifyLight(const Mat& warp, Detection& det) {
  if (det.lit_cells < 40) return;
  Mat hsv;
  cvtColor(warp, hsv, COLOR_BGR2HSV);
  Mat red1, red2, red, green, yellow;
  inRange(hsv, Scalar(0, 120, 150), Scalar(12, 255, 255), red1);
  inRange(hsv, Scalar(168, 120, 150), Scalar(180, 255, 255), red2);
  bitwise_or(red1, red2, red);
  inRange(hsv, Scalar(35, 120, 150), Scalar(85, 255, 255), green);
  inRange(hsv, Scalar(13, 120, 150), Scalar(34, 255, 255), yellow);

  const int r = countNonZero(red);
  const int g = countNonZero(green);
  const int y = countNonZero(yellow);
  if (r >= g && r >= y) det.light = kLightRed;
  if (g >= r && g >= y) det.light = kLightGreen;
  if (y >= r && y >= g) det.light = kLightYellow;
}

Detection evaluate(const Mat& bgr, const Quad& quad) {
  Detection det;
  if (!quad.ok) return det;

  const vector<Point2f> dst = {Point2f(0, 0), Point2f(kWarp, 0), Point2f(kWarp, kWarp),
                               Point2f(0, kWarp)};
  const Mat m = getPerspectiveTransform(quad.pts, dst);
  Mat warp;
  warpPerspective(bgr, warp, m, Size(kWarp, kWarp));

  det.ok = true;
  det.source = quad.source;
  sampleGrid(warp, det);
  matchDigit(det);
  classifyLight(warp, det);
  return det;
}

int lightFromBlobs(const Mat& bgr);

Detection detect(const Mat& bgr) {
  const Quad pcb = locateRedPcb(bgr);
  const Quad lattice = locateLedLattice(bgr);

  Detection best = evaluate(bgr, pcb);
  const Detection alt = evaluate(bgr, lattice);

  auto rank = [](const Detection& d) {
    if (!d.ok) return -1;
    return d.score - (d.digit == 0 ? 30 : 0);
  };
  if (rank(alt) > rank(best)) best = alt;

  best.light = lightFromBlobs(bgr);
  return best;
}

Mat redLightMask(const Mat& bgr, const Mat& hsv) {
  Mat red1, red2, by_hue, by_channel, out;
  inRange(hsv, Scalar(0, 120, 150), Scalar(15, 255, 255), red1);
  inRange(hsv, Scalar(160, 120, 150), Scalar(180, 255, 255), red2);
  bitwise_or(red1, red2, by_hue);

  inRange(bgr, Scalar(0, 0, 100), Scalar(70, 70, 255), by_channel);

  bitwise_or(by_hue, by_channel, out);
  return out;
}

int lightFromBlobs(const Mat& bgr) {
  using clock = std::chrono::steady_clock;
  static int calls = 0;
  static double sum_cvt = 0, sum_red = 0, sum_masks = 0, sum_cont = 0;

  const auto a0 = clock::now();
  Mat hsv;
  cvtColor(bgr, hsv, COLOR_BGR2HSV);
  const auto a1 = clock::now();

  Mat red, green, yellow;
  red = redLightMask(bgr, hsv);
  const auto a2 = clock::now();

  inRange(hsv, Scalar(35, 50, 150), Scalar(98, 255, 255), green);
  inRange(hsv, Scalar(13, 80, 150), Scalar(34, 255, 255), yellow);
  const auto a3 = clock::now();

  const Mat* masks[3] = {&red, &green, &yellow};
  const int states[3] = {kLightRed, kLightGreen, kLightYellow};
  const double image_area = static_cast<double>(bgr.cols) * bgr.rows;

  int best_state = kLightNone;
  double best_area = 0.0;
  for (int i = 0; i < 3; i++) {

    if (cv::countNonZero(*masks[i]) < image_area * 0.002) continue;

    Mat m = masks[i]->clone();

    if (states[i] == kLightGreen) {
      morphologyEx(m, m, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(5, 5)));
    }

    morphologyEx(m, m, MORPH_OPEN, getStructuringElement(MORPH_RECT, Size(3, 3)));
    vector<vector<Point>> contours;
    findContours(m, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    for (const auto& c : contours) {
      const double area = contourArea(c);
      if (area < image_area * 0.003) continue;
      const double perimeter = arcLength(c, true);
      if (perimeter < 1.0) continue;
      const double circularity = 4.0 * CV_PI * area / (perimeter * perimeter);

      if (circularity < 0.40) continue;

      RotatedRect rr = minAreaRect(c);
      if (rr.size.width <= 1 || rr.size.height <= 1) continue;
      const double fill = area / (rr.size.width * rr.size.height);
      if (fill > 0.86) continue;

      Mat blob = Mat::zeros(m.size(), CV_8U);
      drawContours(blob, std::vector<std::vector<Point>>{c}, -1, Scalar(255), -1);
      const Scalar mean_hsv = mean(hsv, blob);
      if (mean_hsv[2] < 150.0) continue;

      if (area > best_area) {
        best_area = area;
        best_state = states[i];
      }
    }
  }
  const auto a4 = clock::now();

  const double cvt_ms = std::chrono::duration<double, std::milli>(a1 - a0).count();
  const double red_ms = std::chrono::duration<double, std::milli>(a2 - a1).count();
  const double msk_ms = std::chrono::duration<double, std::milli>(a3 - a2).count();
  const double cnt_ms = std::chrono::duration<double, std::milli>(a4 - a3).count();
  sum_cvt += cvt_ms; sum_red += red_ms; sum_masks += msk_ms; sum_cont += cnt_ms;
  if (++calls % 30 == 0) {
    printf("  [light细分] cvt=%.0fms 红mask=%.0fms 绿黄mask=%.0fms 轮廓=%.0fms (输入 %dx%d)\n",
           sum_cvt / 30, sum_red / 30, sum_masks / 30, sum_cont / 30, bgr.cols, bgr.rows);
    fflush(stdout);
    sum_cvt = sum_red = sum_masks = sum_cont = 0;
  }
  return best_state;
}

}

constexpr int kShape = 64;

struct ShapeTemplate {
  int digit{0};
  cv::Mat mask;
};

std::vector<ShapeTemplate> loadShapeTemplates() {
  std::vector<ShapeTemplate> out;
  for (int d = 1; d <= 3; d++) {
    char path[64];
    std::snprintf(path, sizeof(path), "/root/t%d.bin", d);
    FILE *f = std::fopen(path, "rb");
    if (!f) continue;
    std::vector<unsigned char> buf(kShape * kShape);
    const size_t n = std::fread(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    if (n != buf.size()) continue;
    ShapeTemplate t;
    t.digit = d;
    t.mask = cv::Mat(kShape, kShape, CV_8U, buf.data()).clone();
    out.push_back(t);
  }
  return out;
}

cv::Mat cropTarget(const cv::Mat &bgr) {
  cv::Mat small;

  cv::resize(bgr, small, cv::Size(320, 180));
  cv::Mat hsv, m1, m2, mask;
  cv::cvtColor(small, hsv, cv::COLOR_BGR2HSV);
  cv::inRange(hsv, cv::Scalar(0, 110, 140), cv::Scalar(12, 255, 255), m1);
  cv::inRange(hsv, cv::Scalar(168, 110, 140), cv::Scalar(180, 255, 255), m2);
  cv::bitwise_or(m1, m2, mask);

  int x0 = mask.cols, x1 = -1, y0 = mask.rows, y1 = -1;
  for (int y = 0; y < mask.rows; y++) {
    const uchar *row = mask.ptr<uchar>(y);
    for (int x = 0; x < mask.cols; x++) {
      if (!row[x]) continue;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
  }
  if (x1 < x0 || (x1 - x0) < 6 || (y1 - y0) < 6) return cv::Mat();

  const double sx = bgr.cols / 320.0, sy = bgr.rows / 180.0;
  const int padx = std::max(40, static_cast<int>((x1 - x0) * sx * 0.45));
  const int pady = std::max(40, static_cast<int>((y1 - y0) * sy * 0.45));
  const int X0 = std::max(0, static_cast<int>(x0 * sx) - padx);
  const int X1 = std::min(bgr.cols, static_cast<int>(x1 * sx) + padx);
  const int Y0 = std::max(0, static_cast<int>(y0 * sy) - pady);
  const int Y1 = std::min(bgr.rows, static_cast<int>(y1 * sy) + pady);
  if (X1 - X0 < 40 || Y1 - Y0 < 40) return cv::Mat();
  return bgr(cv::Rect(X0, Y0, X1 - X0, Y1 - Y0));
}

cv::Mat digitMask(const cv::Mat &crop) {

  cv::Mat src = crop;
  const int max_side = std::max(crop.cols, crop.rows);
  if (max_side > 360) {
    const double s = 360.0 / static_cast<double>(max_side);
    cv::resize(crop, src, cv::Size(), s, s, cv::INTER_AREA);
  }
  cv::Mat hsv, mask;
  cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);
  cv::inRange(hsv, cv::Scalar(0, 0, 245), cv::Scalar(180, 255, 255), mask);
  cv::morphologyEx(mask, mask, cv::MORPH_CLOSE,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
  cv::dilate(mask, mask, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  if (contours.empty()) return cv::Mat();
  const auto it = std::max_element(
      contours.begin(), contours.end(),
      [](const std::vector<cv::Point> &a, const std::vector<cv::Point> &b) {
        return cv::contourArea(a) < cv::contourArea(b);
      });
  const cv::Rect box = cv::boundingRect(*it);
  if (box.width < 8 || box.height < 8) return cv::Mat();
  cv::Mat out;
  cv::resize(mask(box), out, cv::Size(kShape, kShape), 0, 0, cv::INTER_LINEAR);
  return out;
}

int classifyShape(const cv::Mat &bgr, const std::vector<ShapeTemplate> &templates, int &score,
                  int &margin) {
  using clock = std::chrono::steady_clock;
  static int calls = 0;
  static double sum_crop = 0, sum_mask = 0, sum_match = 0;

  score = 0;
  margin = 0;
  if (templates.empty()) return 0;

  const auto s0 = clock::now();
  const cv::Mat crop = cropTarget(bgr);
  const auto s1 = clock::now();

  if (crop.empty()) return 0;
  const cv::Mat obs = digitMask(crop);
  const auto s2 = clock::now();
  if (obs.empty()) return 0;

  cv::imwrite("/tmp/digit_norm.png", obs);

  cv::Mat fobs;
  obs.convertTo(fobs, CV_32F);
  int best_digit = 0;
  double best = -1.0, second = -1.0;
  for (const auto &t : templates) {
    cv::Mat ftpl, res;
    t.mask.convertTo(ftpl, CV_32F);
    cv::matchTemplate(fobs, ftpl, res, cv::TM_CCOEFF_NORMED);
    const double c = res.at<float>(0, 0);
    if (c > best) {
      second = best;
      best = c;
      best_digit = t.digit;
    } else if (c > second) {
      second = c;
    }
  }
  const auto s3 = clock::now();
  sum_crop += std::chrono::duration<double, std::milli>(s1 - s0).count();
  sum_mask += std::chrono::duration<double, std::milli>(s2 - s1).count();
  sum_match += std::chrono::duration<double, std::milli>(s3 - s2).count();
  if (++calls % 30 == 0) {
    printf("  [shape细分] 裁目标=%.0fms 提取形状=%.0fms 模板匹配=%.0fms (裁剪后 %dx%d)\n",
           sum_crop / 30, sum_mask / 30, sum_match / 30, crop.cols, crop.rows);
    fflush(stdout);
    sum_crop = sum_mask = sum_match = 0;
  }
  score = static_cast<int>(std::lround(best * 100));
  margin = static_cast<int>(std::lround((best - second) * 100));
  if (best >= 0.55 && (best - second) >= 0.04) return best_digit;
  return 0;
}

int main() {
  maix::camera::Camera cam(960, 540, maix::image::FMT_BGR888);
  try {
    cam.exp_mode(maix::camera::AeMode::Manual);
    cam.exposure(1500);
    cam.gain(20);
  } catch (...) {
    printf("曝光设置失败，继续用自动曝光\n");
  }
  const std::vector<ShapeTemplate> shape_templates = loadShapeTemplates();
  printf("形状模板数量: %zu\n", shape_templates.size());
  fflush(stdout);

  maix::display::Display *disp = nullptr;
  if (std::getenv("RV_DISPLAY") && std::string(std::getenv("RV_DISPLAY")) == "1") {
    try {
      disp = new maix::display::Display();
    } catch (...) {
      printf("display 打开失败，跳过预览\n");
      disp = nullptr;
    }
  }

  maix::peripheral::uart::UART *serial = nullptr;
  try {
    serial = new maix::peripheral::uart::UART("/dev/ttyS0", 115200);
  } catch (...) {
    printf("UART 打开失败，仅显示不发送\n");
  }

  deque<int> votes;
  int latched = 0;
  int frames = 0;
  int last_digit = 0, last_score = 0, last_margin = 0;
  int last_light = kLightNone;
  int board_now = 0;
  int read_failures = 0;
  int tx_count = 0;
  const auto t_start = std::chrono::steady_clock::now();

  for (;;) {
    const auto t_read0 = std::chrono::steady_clock::now();
    maix::image::Image *img = nullptr;

    try {
      img = cam.read();
    } catch (...) {
      if (++read_failures % 5 == 0) printf("相机读取异常（累计 %d 次），稍后重试\n", read_failures);
      fflush(stdout);
      if (read_failures > 50) return 1;
      usleep(100000);
      continue;
    }
    read_failures = 0;
    if (!img) continue;
    const auto t_read1 = std::chrono::steady_clock::now();

    cv::Mat bgr;

    if (maix::image::image2cv(*img, bgr, false, false) != maix::err::ERR_NONE) {
      delete img;
      continue;
    }

    Detection det;
    if (frames % 2 == 0) {
      try {
        cv::Mat small;
        cv::resize(bgr, small, cv::Size(320, 180));
        last_light = lightFromBlobs(small);
      } catch (...) {

      }
    }
    det.light = last_light;
    const auto t_light1 = std::chrono::steady_clock::now();

    if (latched == 0 && frames % 5 == 0) {
      int sc = 0, mg = 0;

      try {
        last_digit = classifyShape(bgr, shape_templates, sc, mg);
        last_score = sc;
        last_margin = mg;
      } catch (...) {
        last_digit = 0;
      }
      board_now = (last_digit != 0) ? 1 : 0;

    }

    if (latched != 0) board_now = 0;
    if (det.light == kLightRed && board_now) det.light = kLightNone;
    const auto t_shape1 = std::chrono::steady_clock::now();
    det.digit = last_digit;
    det.score = last_score;
    det.margin = last_margin;
    det.ok = (last_digit != 0);
    det.source = last_digit ? 4 : 0;

    if (frames % 10 == 0 && !bgr.empty()) {
      imwrite("/tmp/cv_see.jpg", bgr);
      printf("dump %dx%d ch=%d\n", bgr.cols, bgr.rows, bgr.channels());
      fflush(stdout);
    }

    votes.push_back(det.digit);
    while (votes.size() > 7) votes.pop_front();

    map<int, int> count;
    for (int v : votes) {
      if (v > 0) count[v]++;
    }
    int stable = 0;
    int best_votes = 0;
    for (const auto& entry : count) {
      if (entry.second > best_votes) {
        best_votes = entry.second;
        stable = entry.first;
      }
    }
    if (latched == 0 && best_votes >= 4) latched = stable;

    if (serial) {
      const uint8_t frame[7] = {0xFF, 0xAA, 0x01, static_cast<uint8_t>(latched),
                                static_cast<uint8_t>(det.light), 0x0D, 0x0A};
      const int wr = serial->write(frame, sizeof(frame));

      tx_count++;
      if (frames % 30 == 0) {
        FILE *uf = std::fopen("/tmp/uart_tx.txt", "w");
        if (uf) {
          std::fprintf(uf, "sent=%d last_write=%d frame=FF AA 01 %02X %02X 0D 0A\n",
                       tx_count, wr, latched, det.light);
          std::fclose(uf);
        }
      }
    }

    {
      FILE *sf = std::fopen("/tmp/vstatus.txt", "w");
      if (sf) {
        const double t = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        std::fprintf(sf, "t=%.2f frame=%d digit=%d light=%d score=%d margin=%d cam=%dx%d\n",
                     t, frames, latched, det.light, det.score, det.margin, bgr.cols, bgr.rows);
        std::fclose(sf);
      }
    }

    if (frames % 30 == 0) {
      const double rd_ms = std::chrono::duration<double, std::milli>(t_read1 - t_read0).count();
      const double lg_ms = std::chrono::duration<double, std::milli>(t_light1 - t_read1).count();
      const double sh_ms = std::chrono::duration<double, std::milli>(t_shape1 - t_light1).count();
      printf("f=%d src=%d lit=%d digit=%d score=%d margin=%d light=%d votes=%d "
             "| read=%.0fms light=%.0fms shape=%.0fms(每5帧)\n",
             frames, det.source, det.lit_cells, det.digit, det.score, det.margin, det.light,
             best_votes, rd_ms, lg_ms, sh_ms);
      fflush(stdout);
    }

    char text[128];
    snprintf(text, sizeof(text), "digit:%d src:%d lit:%d score:%d/%d", latched, det.source,
             det.lit_cells, det.score, det.margin);
    img->draw_string(4, 4, text, maix::image::COLOR_GREEN);
    snprintf(text, sizeof(text), "light:%d votes:%d f:%d", det.light, best_votes, frames++);
    img->draw_string(4, 20, text, maix::image::COLOR_GREEN);

    if (disp) disp->show(*img);
    delete img;

    usleep(20000);
  }
}
