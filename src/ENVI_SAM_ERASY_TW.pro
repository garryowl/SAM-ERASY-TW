FUNCTION ENVI_SAM_ERASY_TW_QUOTE_ARGUMENT, value
  COMPILE_OPT IDL2
  value = STRTRIM(value, 2)
  trailing_slashes = 0L
  index = STRLEN(value) - 1L
  WHILE index GE 0 DO BEGIN
    IF STRMID(value, index, 1) NE '\' THEN BREAK
    trailing_slashes = trailing_slashes + 1L
    index = index - 1L
  ENDWHILE
  escaped_slashes = ''
  IF trailing_slashes GT 0 THEN $
    escaped_slashes = STRJOIN(REPLICATE('\', trailing_slashes * 2L), '')
  RETURN, '"' + value + escaped_slashes + '"'
END


FUNCTION ENVI_SAM_ERASY_TW_NORMALIZE_DIRECTORY, value
  COMPILE_OPT IDL2
  value = STRTRIM(value, 2)
  length = STRLEN(value)
  WHILE length GT 3 DO BEGIN
    last_character = STRMID(value, length - 1L, 1)
    IF (last_character NE '\') AND (last_character NE '/') THEN BREAK
    value = STRMID(value, 0, length - 1L)
    length = length - 1L
  ENDWHILE
  RETURN, value
END


FUNCTION ENVI_SAM_ERASY_TW_RUNTIME_ROOT
  COMPILE_OPT IDL2
  source_info = ROUTINE_INFO('ENVI_SAM_ERASY_TW', /SOURCE)
  IF N_ELEMENTS(source_info) EQ 0 THEN RETURN, ''
  source_path = source_info[0].PATH
  IF source_path EQ '' THEN RETURN, ''
  extension_dir = FILE_DIRNAME(source_path)
  IF FILE_TEST(extension_dir + '\envi_pipeline.py') THEN RETURN, extension_dir
  runtime_dir = extension_dir + '\SAM-ERASY-TW_Runtime'
  IF FILE_TEST(runtime_dir + '\envi_pipeline.py') THEN RETURN, runtime_dir
  RETURN, ''
END


FUNCTION ENVI_SAM_ERASY_TW_LAST_LINES, lines, limit
  COMPILE_OPT IDL2
  line_count = N_ELEMENTS(lines)
  IF line_count EQ 0 THEN RETURN, ''
  first_line = line_count - limit
  IF first_line LT 0 THEN first_line = 0
  RETURN, STRJOIN(lines[first_line:line_count - 1], STRING(10B))
END


PRO ENVI_SAM_ERASY_TW_EVENT, event
  COMPILE_OPT IDL2
  IF TAG_NAMES(event, /STRUCTURE_NAME) EQ 'WIDGET_KILL_REQUEST' THEN BEGIN
    WIDGET_CONTROL, event.top, /DESTROY
    RETURN
  ENDIF
  WIDGET_CONTROL, event.top, GET_UVALUE=state
  IF TAG_NAMES(event, /STRUCTURE_NAME) EQ 'WIDGET_TIMER' THEN BEGIN
    IF state.running THEN BEGIN
      progress_path = STRTRIM(state.progress_file, 2)
      IF FILE_TEST(progress_path) THEN BEGIN
        OPENR, unit, progress_path, /GET_LUN
        progress_line = ''
        READF, unit, progress_line
        FREE_LUN, unit
        progress_fields = STRSPLIT(progress_line, '|', /EXTRACT)
        IF N_ELEMENTS(progress_fields) GE 3 THEN BEGIN
          WIDGET_CONTROL, state.progress, SET_VALUE=FIX(progress_fields[0])
          WIDGET_CONTROL, state.progress_text, SET_VALUE=progress_fields[2]
          IF progress_fields[1] EQ 'DONE' THEN BEGIN
            state.running = 0
            WIDGET_CONTROL, event.top, TIMER=0
            WIDGET_CONTROL, state.run_button, SENSITIVE=1
            WIDGET_CONTROL, event.top, SET_UVALUE=state
            repaired_path = STRTRIM(state.output_value, 2) + '\repaired_all_bands.tif'
            IF FILE_TEST(repaired_path) EQ 0 THEN BEGIN
              message_result = DIALOG_MESSAGE( $
                'Processing reported completion, but the repaired raster is missing: ' + $
                repaired_path, /ERROR)
              RETURN
            ENDIF
            envi = ENVI(/CURRENT)
            repaired_raster = envi.OpenRaster(repaired_path, ERROR=open_error)
            IF open_error NE '' THEN BEGIN
              message_result = DIALOG_MESSAGE( $
                'Processing finished, but ENVI could not open the repaired raster: ' + $
                open_error, /ERROR)
              RETURN
            ENDIF
            view = envi.GetView()
            layer = view.CreateLayer(repaired_raster)
            message_result = DIALOG_MESSAGE( $
              'Processing finished successfully. Results: ' + $
              STRTRIM(state.output_value, 2))
            RETURN
          ENDIF
          IF progress_fields[1] EQ 'ERROR' THEN BEGIN
            state.running = 0
            WIDGET_CONTROL, event.top, TIMER=0
            WIDGET_CONTROL, state.run_button, SENSITIVE=1
            WIDGET_CONTROL, event.top, SET_UVALUE=state
            message_result = DIALOG_MESSAGE( $
              'Python processing failed: ' + progress_fields[2] + STRING(10B) + $
              'See the Python log: ' + STRTRIM(state.log_file, 2), /ERROR)
            RETURN
          ENDIF
        ENDIF
      ENDIF
      WIDGET_CONTROL, event.top, TIMER=0.5
    ENDIF
    RETURN
  ENDIF
  WIDGET_CONTROL, event.id, GET_UVALUE=action
  IF SIZE(action, /TYPE) NE 7 THEN BEGIN
    WIDGET_CONTROL, event.top, /DESTROY
    RETURN
  ENDIF

  CASE action OF
    'browse_python': BEGIN
      selected = DIALOG_PICKFILE(PATH=state.python_value, /READ, $
        FILTER='python.exe', TITLE='Select the Python interpreter')
      IF selected NE '' THEN WIDGET_CONTROL, state.python, SET_VALUE=selected
    END
    'browse_input': BEGIN
      envi = ENVI(/CURRENT)
      IF ~OBJ_VALID(envi) THEN BEGIN
        message_result = DIALOG_MESSAGE('Open this tool from an active ENVI session.', /ERROR)
        RETURN
      ENDIF
      selected_raster = envi.UI.SelectInputData(/RASTER, $
        DIALOG_PARENT=event.top, TITLE='Select an open or supported input raster')
      IF OBJ_VALID(selected_raster) THEN BEGIN
        selected_uri = selected_raster.URI
        IF (selected_uri EQ '') OR (FILE_TEST(selected_uri) EQ 0) THEN BEGIN
          message_result = DIALOG_MESSAGE('The selected raster does not have a readable local file path for Python.', /ERROR)
          RETURN
        ENDIF
        WIDGET_CONTROL, state.input, SET_VALUE=selected_uri
      ENDIF
    END
    'browse_output': BEGIN
      output_path = STRTRIM(state.output_value, 2)
      IF output_path EQ '' THEN BEGIN
        selected = DIALOG_PICKFILE(/DIRECTORY, TITLE='Select an output folder')
      ENDIF ELSE BEGIN
        selected = DIALOG_PICKFILE(PATH=output_path, /DIRECTORY, $
          TITLE='Select an output folder')
      ENDELSE
      IF selected NE '' THEN WIDGET_CONTROL, state.output, SET_VALUE=selected
    END
    'run': BEGIN
      WIDGET_CONTROL, state.python, GET_VALUE=python
      WIDGET_CONTROL, state.input, GET_VALUE=input
      WIDGET_CONTROL, state.output, GET_VALUE=output
      WIDGET_CONTROL, state.red, GET_VALUE=red
      WIDGET_CONTROL, state.green, GET_VALUE=green
      WIDGET_CONTROL, state.blue, GET_VALUE=blue
      WIDGET_CONTROL, state.stripe, GET_VALUE=stripe

      project = ENVI_SAM_ERASY_TW_RUNTIME_ROOT()
      python = STRTRIM(python[0], 2)
      input = STRTRIM(input[0], 2)
      output = ENVI_SAM_ERASY_TW_NORMALIZE_DIRECTORY(output[0])
      red = STRTRIM(red[0], 2)
      green = STRTRIM(green[0], 2)
      blue = STRTRIM(blue[0], 2)
      stripe = STRTRIM(stripe[0], 2)

      IF project EQ '' THEN BEGIN
        message_result = DIALOG_MESSAGE( $
          'Cannot find the SAM-ERASY-TW runtime beside the loaded ENVI extension. ' + $
          'Install the SAM-ERASY-TW_Runtime folder next to the .sav file.', /ERROR)
        RETURN
      ENDIF
      IF (python EQ '') OR (input EQ '') OR (output EQ '') THEN BEGIN
        message_result = DIALOG_MESSAGE('Select the Python interpreter, input image, and output folder.')
        RETURN
      ENDIF
      IF (red EQ '') OR (green EQ '') OR (blue EQ '') OR (stripe EQ '') THEN BEGIN
        message_result = DIALOG_MESSAGE('Enter three road bands and one stripe-reference band.')
        RETURN
      ENDIF
      WIDGET_CONTROL, state.output, SET_VALUE=output

      envi = ENVI(/CURRENT)
      IF ~OBJ_VALID(envi) THEN BEGIN
        message_result = DIALOG_MESSAGE('Open this tool from an active ENVI session.', /ERROR)
        RETURN
      ENDIF
      raster = envi.OpenRaster(input, ERROR=open_error)
      IF open_error NE '' THEN BEGIN
        message_result = DIALOG_MESSAGE('ENVI could not open the selected image: ' + open_error, /ERROR)
        RETURN
      ENDIF
      IF raster.NBANDS LT 3 THEN BEGIN
        message_result = DIALOG_MESSAGE('At least three bands are required for road RGB. Found ' + $
          STRTRIM(raster.NBANDS, 2) + ' bands.', /ERROR)
        RETURN
      ENDIF

      python_script = project + '\envi_pipeline.py'
      checkpoint = project + '\01_SAM_ROAD\weights\farm_best.ckpt'
      IF FILE_TEST(python_script) EQ 0 THEN BEGIN
        message_result = DIALOG_MESSAGE('Cannot find the pipeline script: ' + python_script, /ERROR)
        RETURN
      ENDIF
      IF FILE_TEST(checkpoint) EQ 0 THEN BEGIN
        message_result = DIALOG_MESSAGE('Cannot find the model weights: ' + checkpoint, /ERROR)
        RETURN
      ENDIF
      IF FILE_TEST(python) EQ 0 THEN BEGIN
        message_result = DIALOG_MESSAGE('Cannot find Python: ' + python, /ERROR)
        RETURN
      ENDIF

      IF FILE_TEST(output, /DIRECTORY) EQ 0 THEN BEGIN
        message_result = DIALOG_MESSAGE('Output folder does not exist: ' + output, /ERROR)
        RETURN
      ENDIF
      progress_file = STRTRIM(state.progress_file, 2)
      log_file = STRTRIM(state.log_file, 2)

      python_input = output + '\envi_pipeline_input.tif'
      IF FILE_TEST(python_input) THEN FILE_DELETE, python_input
      WIDGET_CONTROL, state.progress_text, $
        SET_VALUE='Exporting selected raster to a temporary TIFF...'
      raster.Export, python_input, 'TIFF', ERROR=export_error
      IF export_error NE '' THEN BEGIN
        message_result = DIALOG_MESSAGE('Could not export the selected raster for Python: ' + $
          export_error, /ERROR)
        RETURN
      ENDIF
      IF FILE_TEST(python_input) EQ 0 THEN BEGIN
        message_result = DIALOG_MESSAGE('ENVI export did not create the temporary input: ' + $
          python_input, /ERROR)
        RETURN
      ENDIF

      command = ENVI_SAM_ERASY_TW_QUOTE_ARGUMENT(python) + ' -u ' + $
        ENVI_SAM_ERASY_TW_QUOTE_ARGUMENT(python_script) + ' --input ' + $
        ENVI_SAM_ERASY_TW_QUOTE_ARGUMENT(python_input) + ' --out ' + $
        ENVI_SAM_ERASY_TW_QUOTE_ARGUMENT(output) + ' --checkpoint ' + $
        ENVI_SAM_ERASY_TW_QUOTE_ARGUMENT(checkpoint) + $
        ' --road-bands ' + red + ' ' + green + ' ' + blue + $
        ' --stripe-band ' + stripe + $
        ' --progress-file ' + $
        ENVI_SAM_ERASY_TW_QUOTE_ARGUMENT(progress_file) + $
        ' --log-file ' + ENVI_SAM_ERASY_TW_QUOTE_ARGUMENT(log_file) + $
        ' --delete-input-on-exit'
      IF FILE_TEST(progress_file) THEN FILE_DELETE, progress_file
      IF FILE_TEST(log_file) THEN FILE_DELETE, log_file
      SPAWN, command, /NOSHELL, /NOWAIT
      state.running = 1
      state.output_value = output
      WIDGET_CONTROL, state.progress, SET_VALUE=0
      WIDGET_CONTROL, state.progress_text, SET_VALUE='Starting Python processing...'
      WIDGET_CONTROL, state.run_button, SENSITIVE=0
      WIDGET_CONTROL, event.top, SET_UVALUE=state
      WIDGET_CONTROL, event.top, TIMER=0.5
    END
    'close': WIDGET_CONTROL, event.top, /DESTROY
    'progress': RETURN
    ELSE:
  ENDCASE
END


PRO ENVI_SAM_ERASY_TW_extensions_init
  COMPILE_OPT IDL2
  envi = ENVI(/CURRENT)
  IF ~OBJ_VALID(envi) THEN BEGIN
    MESSAGE, 'The ENVI extension initializer must run inside an active ENVI session.'
  ENDIF
  envi.AddExtension, 'SAM-ERASY-TW', 'ENVI_SAM_ERASY_TW', $
    PATH='SAM-ERASY-TW', $
    DESCRIPTION='Extract roads, segment fields, and remove striping'
END


PRO ENVI_SAM_ERASY_TW, event
  COMPILE_OPT IDL2
  python_default = ''
  IF GETENV('CONDA_PREFIX') NE '' THEN $
    python_default = GETENV('CONDA_PREFIX') + '\python.exe'
  input_default = ''
  output_default = ''

  base = WIDGET_BASE(TITLE='SAM-ERASY-TW for ENVI 5+', /COLUMN, $
    XSIZE=700, YSIZE=390)

  row = WIDGET_BASE(base, /ROW)
  label_id = WIDGET_TEXT(row, VALUE='Python.exe:', XSIZE=18)
  python_id = WIDGET_TEXT(row, VALUE=python_default, XSIZE=48, /EDITABLE)
  button_id = WIDGET_BUTTON(row, VALUE='Browse...', UVALUE='browse_python')

  row = WIDGET_BASE(base, /ROW)
  label_id = WIDGET_TEXT(row, VALUE='Input raster:', XSIZE=18)
  input_id = WIDGET_TEXT(row, VALUE=input_default, XSIZE=48, /EDITABLE)
  button_id = WIDGET_BUTTON(row, VALUE='Browse...', UVALUE='browse_input')

  row = WIDGET_BASE(base, /ROW)
  label_id = WIDGET_TEXT(row, VALUE='Output folder:', XSIZE=18)
  output_id = WIDGET_TEXT(row, VALUE=output_default, XSIZE=48, /EDITABLE)
  button_id = WIDGET_BUTTON(row, VALUE='Browse...', UVALUE='browse_output')

  row = WIDGET_BASE(base, /ROW)
  label_id = WIDGET_TEXT(row, VALUE='Road RGB bands (1-based):', XSIZE=25)
  red_id = WIDGET_TEXT(row, VALUE='3', XSIZE=5, /EDITABLE)
  green_id = WIDGET_TEXT(row, VALUE='2', XSIZE=5, /EDITABLE)
  blue_id = WIDGET_TEXT(row, VALUE='1', XSIZE=5, /EDITABLE)

  row = WIDGET_BASE(base, /ROW)
  label_id = WIDGET_TEXT(row, VALUE='Stripe reference band (1-based):', XSIZE=32)
  stripe_id = WIDGET_TEXT(row, VALUE='1', XSIZE=5, /EDITABLE)

  row = WIDGET_BASE(base, /ROW)
  label_id = WIDGET_TEXT(row, $
    VALUE='Runtime files and weights are located beside the ENVI extension.', XSIZE=58)
  run_button_id = WIDGET_BUTTON(row, VALUE='Run', UVALUE='run')
  close_button_id = WIDGET_BUTTON(row, VALUE='Close', UVALUE='close')

  progress_text_id = WIDGET_TEXT(base, VALUE='Idle', XSIZE=75)
  progress_id = WIDGET_SLIDER(base, MINIMUM=0, MAXIMUM=100, VALUE=0, $
    XSIZE=65, /SUPPRESS_VALUE, UVALUE='progress')

  state = {python:python_id, input:input_id, output:output_id, $
    red:red_id, green:green_id, blue:blue_id, stripe:stripe_id, $
    progress:progress_id, progress_text:progress_text_id, $
    run_button:run_button_id, running:0, $
    progress_file:STRJOIN(REPLICATE(' ', 1024), ''), $
    log_file:STRJOIN(REPLICATE(' ', 1024), ''), $
    python_value:python_default, input_value:input_default, $
    output_value:STRJOIN(REPLICATE(' ', 1024), '')}
  runtime_root = ENVI_SAM_ERASY_TW_RUNTIME_ROOT()
  IF runtime_root NE '' THEN BEGIN
    state.progress_file = runtime_root + '\envi_pipeline_progress.txt'
    state.log_file = runtime_root + '\envi_pipeline.log'
  ENDIF ELSE BEGIN
    state.progress_file = 'envi_pipeline_progress.txt'
    state.log_file = 'envi_pipeline.log'
  ENDELSE
  WIDGET_CONTROL, base, SET_UVALUE=state
  WIDGET_CONTROL, base, /REALIZE
  WIDGET_CONTROL, progress_id, SENSITIVE=0
  XMANAGER, 'ENVI_SAM_ERASY_TW', base, EVENT_HANDLER='ENVI_SAM_ERASY_TW_EVENT'
END
