#define STB_IMAGE_RESIZE_IMPLEMENTATION
#define SDL_MAIN_USE_CALLBACKS (1)
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <onnxruntime_c_api.h>
#include <stb_image_resize2.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define TITLE          ("Gestures")
#define MODEL_PATH     ("/home/f01zy/Programming/Gestures/resources/hand_landmark_sparse_Nx3x224x224.onnx")
#define FPS            (15.0f)
#define SCREEN_WIDTH   (600.0f)
#define SCREEN_HEIGHT  (480.0f)
#define FRAME_WIDTH    (640.0f)
#define FRAME_HEIGHT   (480.0f)
#define FRAME_SIZE     ((FRAME_WIDTH) * (FRAME_HEIGHT) * 3 * sizeof(uint8_t))
#define FRAME_PITCH    ((FRAME_WIDTH) * 3)
#define INPUT_CHANNELS (3)
#define INPUT_HEIGHT   (224)
#define INPUT_WIDTH    (224)
#define INPUT_SIZE     (1 * (INPUT_CHANNELS) * (INPUT_HEIGHT) * (INPUT_WIDTH) * sizeof(float))
#define RESIZED_SIZE   (1 * (INPUT_CHANNELS) * (INPUT_HEIGHT) * (INPUT_WIDTH) * sizeof(uint8_t))
#define LEN(arr)       (sizeof(arr) / sizeof(*arr))

typedef struct {
  SDL_Window *window;
  SDL_Renderer *renderer;
  float prev_frame;
} State;

typedef struct {
  SDL_Texture *texture;
  uint8_t *frame;
  uint8_t *resized_frame;
  float *input_data;
  FILE *camera;
} Resources;

typedef struct {
  OrtEnv *env;
  const OrtApi *api;
  OrtSessionOptions *options;
  OrtSession *session;
  OrtMemoryInfo *memory_info;
  OrtValue *input_tensor;
} Ort;

typedef struct {
  State state;
  Resources res;
  Ort ort;
} App;

typedef struct {
  float x, y, z;
} Vec3;

const int64_t input_shape[] = {1, INPUT_CHANNELS, INPUT_HEIGHT, INPUT_WIDTH};
const char *input_names[] = {"input"};
const size_t input_names_len = LEN(input_names);
const char *output_names[] = {"xyz_x21", "hand_score", "lefthand_0_or_righthand_1"};
const size_t output_names_len = LEN(output_names);
const size_t counts[] = {63, 1, 1};
const size_t edges[][2] = {{0, 1},   {1, 2},   {2, 3},   {3, 4},   {5, 6},   {6, 7}, {7, 8},  {9, 10}, {10, 11}, {11, 12}, {13, 14},
                           {14, 15}, {15, 16}, {17, 18}, {18, 19}, {19, 20}, {0, 5}, {0, 17}, {5, 9},  {9, 13},  {13, 17}};

#define CHECK_ORT_ERROR(ort, val) (internal_ort_error_check((ort), (val), #val, __FILE__, __LINE__))

void internal_ort_error_check(Ort *ort, OrtStatus *status, const char *text, const char *file, int line) {
  if (!status) return;
  printf("Got onnxruntime error: %s, (%s at line %d in %s)\n", ort->api->GetErrorMessage(status), text, line, file);
  ort->api->ReleaseStatus(status);
  exit(1);
}

float get_deltatime(float prev) { return (SDL_GetTicks() - prev) / 1000.0f; }

bool check_frame_delay(float prev) {
  static const float need = 1.0f / FPS;
  float dt = get_deltatime(prev);
  return dt >= need;
}

bool initialize_camera_pipe(FILE **camera) {
  const char *cmd = "ffmpeg"
                    " -f v4l2 -framerate 15 -video_size 640x480 -input_format yuyv422 -i /dev/video0"
                    " -f rawvideo -pix_fmt rgb24 -vf hflip - 2>/dev/null";

  *camera = popen(cmd, "r");
  if (!(*camera)) {
    printf("Failed to open ffmpeg pipe\n");
    return false;
  }
  return true;
}

void hwc_to_chw(const uint8_t *src, float *dst, int H, int W, int C) {
  int plane_size = H * W;
  for (int h = 0; h < H; ++h) {
    for (int w = 0; w < W; ++w) {
      for (int c = 0; c < C; ++c) {
        int hwc_idx = (h * W + w) * C + c;
        int chw_idx = c * plane_size + h * W + w;
        dst[chw_idx] = src[hwc_idx] / 255.0f;
      }
    }
  }
}

void frame_to_input_data(const uint8_t *frame, uint8_t *resized_frame, float *data) {
  uint8_t *resized = stbir_resize_uint8_linear(frame, FRAME_WIDTH, FRAME_HEIGHT, 0, resized_frame, INPUT_WIDTH, INPUT_HEIGHT, 0, STBIR_RGB);
  if (!resized) {
    printf("Failed to resize original frame to input data format\n");
    exit(1);
  }
  hwc_to_chw(resized, data, INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS);
}

bool read_camera_pipe(FILE *camera, uint8_t *frame_buffer) { return fread(frame_buffer, 1, FRAME_SIZE, camera) == FRAME_SIZE; }

bool get_output_values(Ort *ort, Resources *res, float **output_values) {
  const OrtValue *input_tensors[] = {ort->input_tensor};
  OrtValue *output_tensors[output_names_len];
  size_t output_element_count = 0;

  for (int i = 0; i < LEN(output_tensors); i++) {
    output_tensors[i] = NULL;
  }

  frame_to_input_data(res->frame, res->resized_frame, res->input_data);
  CHECK_ORT_ERROR(ort, ort->api->Run(ort->session, NULL, input_names, input_tensors, input_names_len, output_names, output_names_len, output_tensors));

  for (int i = 0; i < LEN(output_tensors); i++) {
    OrtValue *output_tensor = output_tensors[i];
    if (!output_tensor) {
      printf("Failed to get output tensor\n");
      return false;
    }

    OrtTensorTypeAndShapeInfo *output_info;
    CHECK_ORT_ERROR(ort, ort->api->GetTensorTypeAndShape(output_tensor, &output_info));
    CHECK_ORT_ERROR(ort, ort->api->GetTensorShapeElementCount(output_info, &output_element_count));
    ort->api->ReleaseTensorTypeAndShapeInfo(output_info);
    if (output_element_count != counts[i]) {
      printf("Output element count must be %d, but it is %d\n", (int)counts[i], (int)output_element_count);
      return false;
    }

    CHECK_ORT_ERROR(ort, ort->api->GetTensorData(output_tensor, (const void **)&output_values[i]));
  }

  for (int i = 0; i < LEN(output_tensors); i++) {
    ort->api->ReleaseValue(output_tensors[i]);
  }

  return true;
}

void render_hand(SDL_Renderer *renderer, float *data) {
  Vec3 points[21];
  for (int i = 0; i < LEN(points); i++) {
    points[i] = (Vec3){
      data[i * 3 + 0] * (FRAME_WIDTH / INPUT_WIDTH),
      data[i * 3 + 1] * (FRAME_HEIGHT / INPUT_HEIGHT),
      data[i * 3 + 2],
    };
  }
  for (int i = 0; i < LEN(edges); i++) {
    Vec3 a = points[edges[i][0]], b = points[edges[i][1]];
    SDL_RenderLine(renderer, a.x, a.y, b.x, b.y);
  }
}

SDL_AppResult SDL_AppInit(void **appstate, int argc, char *argv[]) {
  SDL_SetAppMetadata("Gestures", "1.0.0", NULL);
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    SDL_Log("Failed to initialize SDL: %s\n", SDL_GetError());
    return SDL_APP_FAILURE;
  }

  App *app = SDL_calloc(1, sizeof(App));
  State *state = &app->state;
  Resources *res = &app->res;
  Ort *ort = &app->ort;

  if (!SDL_CreateWindowAndRenderer(TITLE, SCREEN_WIDTH, SCREEN_HEIGHT, 0, &state->window, &state->renderer)) {
    SDL_Log("Failed to create window and renderer: %s\n", SDL_GetError());
    return SDL_APP_FAILURE;
  }

  res->frame = SDL_malloc(FRAME_SIZE);
  res->resized_frame = SDL_malloc(RESIZED_SIZE);
  res->input_data = SDL_malloc(INPUT_SIZE);
  res->texture = SDL_CreateTexture(state->renderer, SDL_PIXELFORMAT_RGB24, SDL_TEXTUREACCESS_STREAMING, FRAME_WIDTH, FRAME_HEIGHT);
  if (!initialize_camera_pipe(&res->camera)) return SDL_APP_FAILURE;

  ort->api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  CHECK_ORT_ERROR(ort, ort->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "logid", &ort->env));
  CHECK_ORT_ERROR(ort, ort->api->CreateSessionOptions(&ort->options));
  CHECK_ORT_ERROR(ort, ort->api->CreateSession(ort->env, MODEL_PATH, ort->options, &ort->session));
  CHECK_ORT_ERROR(ort, ort->api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &ort->memory_info));
  CHECK_ORT_ERROR(ort, ort->api->CreateTensorWithDataAsOrtValue(ort->memory_info, res->input_data, INPUT_SIZE, input_shape, 4,
                                                                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &ort->input_tensor));

  *appstate = app;
  return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void *appstate) {
  App *app = appstate;
  State *state = &app->state;
  Resources *res = &app->res;
  Ort *ort = &app->ort;
  float *output_values[output_names_len];

  // clang-format off
  if (!check_frame_delay(state->prev_frame)      ||
      !read_camera_pipe(res->camera, res->frame) ||
      !get_output_values(ort, res, output_values)) return SDL_APP_CONTINUE;
  // clang-format on

  SDL_UpdateTexture(res->texture, NULL, res->frame, FRAME_PITCH);
  SDL_RenderTexture(state->renderer, res->texture, NULL, NULL);

  float hand_score = output_values[1][0];
  if (hand_score > 0.1f) render_hand(state->renderer, output_values[0]);

  state->prev_frame = SDL_GetTicks();
  SDL_RenderPresent(state->renderer);
  return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void *appstate, SDL_Event *event) {
  switch (event->type) {
  case SDL_EVENT_QUIT:
    return SDL_APP_SUCCESS;
  }
  return SDL_APP_CONTINUE;
}

void SDL_AppQuit(void *appstate, SDL_AppResult result) {
  App *app = appstate;
  Resources *res = &app->res;
  Ort *ort = &app->ort;

  pclose(res->camera);
  SDL_DestroyTexture(res->texture);
  SDL_free(res->frame);
  SDL_free(res->resized_frame);
  SDL_free(res->input_data);

  ort->api->ReleaseValue(ort->input_tensor);
  ort->api->ReleaseMemoryInfo(ort->memory_info);
  ort->api->ReleaseSession(ort->session);
  ort->api->ReleaseSessionOptions(ort->options);
  ort->api->ReleaseEnv(ort->env);

  SDL_free(app);
}
