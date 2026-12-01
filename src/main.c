/*
 * TODO:
 * 1. Add the stb_image_resize header and resize the frame buffer before normalizing it.
 * 2. Use the input_data buffer instead the frame_buffer as the input tensor data.
 */

#define SDL_MAIN_USE_CALLBACKS (1)
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <onnxruntime_c_api.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define TITLE         ("Gestures")
#define MODEL_PATH    ("/home/f01zy/Programming/Gestures/resources/hand_landmark_full.onnx")
#define FPS           (60.0f)
#define SCREEN_WIDTH  (600.0f)
#define SCREEN_HEIGHT (480.0f)
#define CAMERA_WIDTH  (640.0f)
#define CAMERA_HEIGHT (480.0f)
#define FRAME_SIZE    ((CAMERA_WIDTH) * (CAMERA_HEIGHT) * 3)
#define FRAME_PITCH   ((CAMERA_WIDTH) * 3)

typedef struct {
  SDL_Window *window;
  SDL_Renderer *renderer;
  float prev_frame;
} State;

typedef struct {
  SDL_Texture *texture;
  uint8_t *frame_buffer;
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
  OrtValue *output_tensor;
  OrtTensorTypeAndShapeInfo *output_info;
} Ort;

typedef struct {
  State state;
  Resources res;
  Ort ort;
} App;

const int64_t input_shape[] = {1, 256, 256, 3};
const size_t input_size = input_shape[0] * input_shape[1] * input_shape[2] * input_shape[3];
const char *input_names[] = {"inputs:0"};
const size_t input_names_len = sizeof(input_names) / sizeof(*input_names);
const char *output_names[] = {"Identity:0", "Identity_1:0", "Identity_2:0"};
const size_t output_names_len = sizeof(output_names) / sizeof(*output_names);

float get_deltatime(float prev) { return (SDL_GetTicks() - prev) / 1000.0f; }

bool check_frame_delay(float prev) {
  static const float need = 1.0f / FPS;
  float dt = get_deltatime(prev);
  return dt >= need;
}

bool initialize_camera_pipe(FILE **camera) {
  const char *cmd = "ffmpeg"
                    " -f v4l2 -framerate 30 -video_size 640x480 -input_format yuyv422 -i /dev/video0"
                    " -f rawvideo -pix_fmt rgb24 -vf hflip - 2>/dev/null";

  *camera = popen(cmd, "r");
  if (!(*camera)) {
    printf("Failed to open ffmpeg pipe\n");
    return false;
  }
  return true;
}

void normalize_camera_frame(float *data, uint8_t *frame) {
  for (int c = 0; c < 3; c++) {
    for (int h = 0; h < 224; h++) {
      for (int w = 0; w < 224; w++) {
        int src_idx = (h * 224 + w) * 3 + c;
        int dst_idx = c * 224 * 224 + h * 224 + w;
        data[dst_idx] = frame[src_idx] / 255.0f;
      }
    }
  }
}

bool read_camera_pipe(FILE *camera, uint8_t *frame_buffer) { return fread(frame_buffer, 1, FRAME_SIZE, camera) == FRAME_SIZE; }

#define CHECK_ORT_ERROR(ort, val) (internal_ort_error_check((ort), (val), #val, __FILE__, __LINE__))

static void internal_ort_error_check(Ort *ort, OrtStatus *status, const char *text, const char *file, int line) {
  if (!status) return;
  printf("Got onnxruntime error: %s, (%s at line %d in %s)\n", ort->api->GetErrorMessage(status), text, line, file);
  ort->api->ReleaseStatus(status);
  exit(1);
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

  res->frame_buffer = SDL_malloc(FRAME_SIZE);
  res->input_data = SDL_malloc(input_size);
  res->texture = SDL_CreateTexture(state->renderer, SDL_PIXELFORMAT_RGB24, SDL_TEXTUREACCESS_STREAMING, CAMERA_WIDTH, CAMERA_HEIGHT);
  if (!initialize_camera_pipe(&res->camera)) return SDL_APP_FAILURE;

  ort->api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  CHECK_ORT_ERROR(ort, ort->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "logid", &ort->env));
  CHECK_ORT_ERROR(ort, ort->api->CreateSessionOptions(&ort->options));
  CHECK_ORT_ERROR(ort, ort->api->CreateSession(ort->env, MODEL_PATH, ort->options, &ort->session));
  CHECK_ORT_ERROR(ort, ort->api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &ort->memory_info));
  CHECK_ORT_ERROR(ort, ort->api->CreateTensorWithDataAsOrtValue(ort->memory_info, res->frame_buffer, FRAME_SIZE, input_shape, 4,
                                                                ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, &ort->input_tensor));

  *appstate = state;
  return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void *appstate) {
  App *app = appstate;
  State *state = &app->state;
  Resources *res = &app->res;
  Ort *ort = &app->ort;
  size_t output_element_count = 0;
  float *output_values = NULL;

  if (!check_frame_delay(state->prev_frame)) return SDL_APP_CONTINUE;
  if (!read_camera_pipe(res->camera, res->frame_buffer)) return SDL_APP_CONTINUE;

  CHECK_ORT_ERROR(ort, ort->api->Run(ort->session, NULL, input_names, (const OrtValue *const *)&ort->input_tensor, input_names_len, output_names,
                                     output_names_len, &ort->output_tensor));
  CHECK_ORT_ERROR(ort, ort->api->GetTensorTypeAndShape(ort->output_tensor, &ort->output_info));
  CHECK_ORT_ERROR(ort, ort->api->GetTensorShapeElementCount(ort->output_info, &output_element_count));
  if (output_element_count != output_names_len) {
    printf("Expected to get %d output values, got %d instead!\n", (int)output_names_len, (int)output_element_count);
    exit(1);
  }
  CHECK_ORT_ERROR(ort, ort->api->GetTensorMutableData(ort->output_tensor, (void **)&output_values));

  SDL_UpdateTexture(res->texture, NULL, res->frame_buffer, FRAME_PITCH);
  SDL_RenderTexture(state->renderer, res->texture, NULL, NULL);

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
  SDL_free(res->frame_buffer);

  ort->api->ReleaseTensorTypeAndShapeInfo(ort->output_info);
  ort->api->ReleaseValue(ort->output_tensor);
  ort->api->ReleaseValue(ort->input_tensor);
  ort->api->ReleaseMemoryInfo(ort->memory_info);
  ort->api->ReleaseSession(ort->session);
  ort->api->ReleaseSessionOptions(ort->options);
  ort->api->ReleaseEnv(ort->env);

  SDL_free(app);
}
