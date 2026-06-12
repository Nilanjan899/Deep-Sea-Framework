#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>   // POSIX directory API
#include "glob.h"

static char *double_slash_path(const char *dir, const char *file) {
    // Build "dir//file" style path
    size_t len = strlen(dir) + strlen(file) + 3; // +3 for "//" and '\0'
    char *path = malloc(len);
    if (!path) return NULL;
    snprintf(path, len, "%s//%s", dir, file);
    return path;
}

char **list_files(const char *dirpath, int *count) {
    DIR *dir = opendir(dirpath);
    if (!dir) {
        perror("opendir failed");
        *count = 0;
        return NULL;
    }

    struct dirent *entry;
    char **files = NULL;
    int capacity = 0;
    int n = 0;

    while ((entry = readdir(dir)) != NULL) {
        // Skip "." and ".."
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0)
            continue;

        if (n >= capacity) {
            capacity = capacity ? capacity * 2 : 8;
            files = realloc(files, capacity * sizeof(char *));
        }

        files[n++] = double_slash_path(dirpath, entry->d_name);
    }

    closedir(dir);
    *count = n;
    return files;
}