#define SDL_MAIN_USE_CALLBACKS (1)
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <SDL3/SDL_render.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define TITLE         ("Gestures")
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
  SDL_Texture *texture;
  uint8_t *frame_buffer;
  FILE *camera;
  float prev_frame;
} State;

float get_deltatime(float prev) { return (SDL_GetTicks() - prev) / 1000.0f; }

bool check_frame_delay(float prev) {
  static const float need = 1.0f / FPS;
  float dt = get_deltatime(prev);
  return dt >= need;
}

bool initialize_camera_pipe(FILE **camera) {
  const char *cmd = "ffmpeg -f v4l2 -framerate 30 -video_size 640x480 -input_format yuyv422 -i /dev/video0 -f rawvideo -pix_fmt rgb24 -vf hflip - 2>/dev/null";
  *camera = popen(cmd, "r");
  if (!(*camera)) {
    printf("Failed to open ffmpeg pipe\n");
    return false;
  }
  return true;
}

bool read_camera_pipe(FILE *camera, uint8_t *frame_buffer) { return fread(frame_buffer, 1, FRAME_SIZE, camera) == FRAME_SIZE; }

SDL_AppResult SDL_AppInit(void **appstate, int argc, char *argv[]) {
  SDL_SetAppMetadata("Gestures", "1.0.0", NULL);
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    SDL_Log("Failed to initialize SDL: %s\n", SDL_GetError());
    return SDL_APP_FAILURE;
  }

  State *state = SDL_calloc(1, sizeof(State));
  if (!SDL_CreateWindowAndRenderer(TITLE, SCREEN_WIDTH, SCREEN_HEIGHT, 0, &state->window, &state->renderer)) {
    SDL_Log("Failed to create window and renderer: %s\n", SDL_GetError());
    return SDL_APP_FAILURE;
  }

  state->frame_buffer = SDL_malloc(FRAME_SIZE);
  state->texture = SDL_CreateTexture(state->renderer, SDL_PIXELFORMAT_RGB24, SDL_TEXTUREACCESS_STREAMING, CAMERA_WIDTH, CAMERA_HEIGHT);
  if (!initialize_camera_pipe(&state->camera)) return SDL_APP_FAILURE;

  *appstate = state;
  return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void *appstate) {
  State *state = appstate;

  if (!check_frame_delay(state->prev_frame)) return SDL_APP_CONTINUE;
  if (!read_camera_pipe(state->camera, state->frame_buffer)) return SDL_APP_CONTINUE;
  SDL_UpdateTexture(state->texture, NULL, state->frame_buffer, FRAME_PITCH);
  SDL_RenderTexture(state->renderer, state->texture, NULL, NULL);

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
  State *state = appstate;
  pclose(state->camera);
  SDL_DestroyTexture(state->texture);
  SDL_free(state->frame_buffer);
  SDL_free(state);
}
