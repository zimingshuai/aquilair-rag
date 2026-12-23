{{- define "buildrunenv" -}}
{{- range $key0, $val0 := .Values.application }}
    {{- if kindIs "map" $val0 }}
      {{- range $key1, $val1 := $val0 }}
        {{- if kindIs "map" $val1 }}
          {{- range $key2, $val2 := $val1 }}
- name: {{ $key0 | upper }}_{{ $key1 | upper }}_{{ $key2 | upper }}
  value: {{ $val2 | quote }}
          {{- end }}
        {{- else }}
- name: {{ $key0 | upper }}_{{ $key1 | upper }}
  value: {{ $val1 | quote }}
        {{- end }}
      {{- end }}
    {{- else }}
- name: {{ $key0 | upper }}
  value: {{ $val0 | quote }}
    {{- end }}
{{- end }}
{{- end }}
